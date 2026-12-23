"""Обучение одной стадии: данные -> цикл -> усреднение чекпоинтов -> один файл модели."""
import copy

import mlflow
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast

from common.monitoring.idempotence import get_hash_from_dict
from common.monitoring.mlflow import setup_mlflow
from common.settings import get_config
from common.settings.device import get_device_info, resolve_device
from dataloader.dpo_dataloader import DPODataset, dpo_collate_fn
from dataloader.pt_dataloader import PackedLLMDataset
from dataloader.sft_dataloader import SFTDataset, sft_collate_fn
from model_core import build_model, load_model_package, save_model_package
from model_core.generation import is_correct, sample
from train.alignment.dpo.train_step import dpo_eval_step, dpo_train_step
from train.rlvr.train_step import rlvr_train_step
from train.checkpoint import (
    average_checkpoints, cleanup_old_checkpoints, find_latest_checkpoint,
    load_checkpoint, save_checkpoint,
)
from train.loop import run_training_loop
from train.optimizers.build_optimizer import build_optimizer
from train.pt.eval_step import eval_step
from train.pt.train_step import train_step
from train.sft.eval_step import sft_eval_step
from train.sft.train_step import sft_train_step

KEEP_CHECKPOINTS = 10
EVAL_BATCHES = 50


TEXT_STAGES = ("pt", "mid")


def _datasets(stage: str, data_dir, cfg, tokenizer):
    """Возвращает (train, val, collate) для стадии."""
    result = []
    for split in ("train", "val"):
        folder = data_dir / "dataset" / split
        files = (folder / "data.bin", folder / "index.parquet")
        if stage in TEXT_STAGES:
            result.append(PackedLLMDataset(*files, context_length=cfg.max_len, dtype=np.int16))
        elif stage == "sft":
            result.append(SFTDataset(*files, max_len=cfg.max_len, tokenizer=tokenizer))
        elif stage == "align":
            result.append(DPODataset(folder / "preferences.parquet", cfg.max_len, tokenizer.bos_token_id))
        else:
            tasks = pq.read_table(folder / "tasks.parquet").to_pylist()
            tasks = [t for t in tasks if len(t["prompt_ids"]) < cfg.max_len]
            if not tasks:
                raise ValueError(f"Нет задач короче max_len={cfg.max_len} в {folder}")
            result.append(tasks)
    collate = {"sft": sft_collate_fn, "align": dpo_collate_fn, "rlvr": lambda rows: rows[0]}.get(stage)
    return result[0], result[1], collate


def run_stage(paths, logger):
    stage = paths.stage
    config = get_config(paths)
    cfg = config.training
    config_hash = get_hash_from_dict(config.model_dump())
    data_dir = paths.work_dir("data")
    work_dir = paths.work_dir()
    checkpoint_dir = work_dir / "checkpoints"
    device = resolve_device()
    logger.info("Стадия %s | device: %s", stage, get_device_info(device))

    tokenizer = PreTrainedTokenizerFast.from_pretrained((data_dir / "tokenizer").as_posix())
    model = build_model(config.model)
    inputs = {"data": data_dir, "model_config": paths.work_dir("model") / "config.json"}

    # Все стадии после pt продолжают веса предыдущей
    reference = None
    if stage != "pt":
        previous = paths.model_file(paths.prev_stage)
        source, _ = load_model_package(previous)
        model.load_state_dict(source.state_dict())
        inputs["previous_model"] = previous
        if stage in ("align", "rlvr"):  # замороженная копия для DPO и KL
            if cfg.beta is None:
                raise ValueError(f"Для стадии {stage} нужен параметр beta")
            reference = copy.deepcopy(source).to(device).eval().requires_grad_(False)
    model.to(device).train()

    optimizer = build_optimizer(config, model)
    train_ds, val_ds, collate = _datasets(stage, data_dir, cfg, tokenizer)
    batch_size = 1 if stage == "rlvr" else cfg.batch_size  # в rlvr батч — это group_size
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, collate_fn=collate)

    start_step = 0
    last = find_latest_checkpoint(checkpoint_dir)
    if last is not None:
        checkpoint = load_checkpoint(checkpoint_dir, last, model, optimizer, device)
        if checkpoint.get("config_hash") != config_hash:
            raise RuntimeError(f"Чекпоинты в {checkpoint_dir} от другого конфига, очисти папку")
        start_step = last + 1
        logger.info("Продолжаю с шага %d", start_step)

    setup_mlflow(work_dir / "mlflow", config, f"{stage}_run", stage)
    data_iter = iter(train_loader)

    def next_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)

    def micro_step():
        batch = next_batch()
        if stage == "rlvr":
            return rlvr_train_step(model, reference, batch, tokenizer, cfg, config.model.sequence.max_length, device)
        batch = {k: v.to(device) for k, v in batch.items()}
        if stage == "align":
            loss, metrics = dpo_train_step(model, reference, **batch, beta=cfg.beta,
                                           grad_accum_steps=cfg.gradient_accumulation_steps)
            tokens = int(batch["chosen_mask"].sum() + batch["rejected_mask"].sum())
            return loss, metrics | {"tokens": tokens}
        step_fn = train_step if stage in TEXT_STAGES else sft_train_step
        return step_fn(model, batch, cfg.gradient_accumulation_steps)

    def on_step(step, loss, lr, grad_norm, elapsed, metrics):
        if step % 10 == 0:
            logger.info("Step %d | loss=%.4f | lr=%.2e | grad=%.2f", step, loss, lr, grad_norm)
            mlflow.log_metrics({"train_loss": loss, "lr": lr, "grad_norm": grad_norm}, step=step)

    def save(step, loss, is_best=False):
        save_checkpoint(model, optimizer, step, loss, checkpoint_dir,
                        is_best=is_best, config_hash=config_hash)
        cleanup_old_checkpoints(checkpoint_dir, keep_last=KEEP_CHECKPOINTS)

    def evaluate(step):
        """Чем меньше, тем лучше: loss, а для rlvr — доля нерешённых задач."""
        total, count = 0.0, 0
        for batch in val_loader:
            if stage == "rlvr":
                stop = {tokenizer.convert_tokens_to_ids("<|assistant_end|>"), tokenizer.eos_token_id}
                tokens, generated = sample(model, batch["prompt_ids"], 1, cfg.max_new_tokens,
                                           config.model.sequence.max_length, stop, 0, device)
                start = len(batch["prompt_ids"])
                text = tokenizer.decode(tokens[0, start:][generated[0, start:]].tolist(), skip_special_tokens=True)
                result = 1.0 - is_correct(text, batch["answer"])
            else:
                batch = {k: v.to(device) for k, v in batch.items()}
                if stage == "align":
                    result = dpo_eval_step(model, reference, **batch, beta=cfg.beta)[0]
                elif stage == "sft":
                    result = sft_eval_step(model, batch)[0]
                else:
                    result = eval_step(model, batch)
            total, count = total + result, count + 1
            if count >= EVAL_BATCHES:
                break
        model.train()
        loss = total / max(count, 1)
        logger.info("Eval @%d | val=%.4f", step, loss)
        mlflow.log_metrics({"val_loss": loss}, step=step)
        return loss

    results = run_training_loop(
        start_step=start_step, max_steps=cfg.max_steps, warmup_steps=cfg.warmup_steps,
        learning_rate=cfg.learning_rate, min_learning_rate=cfg.min_learning_rate,
        grad_clip_norm=cfg.grad_clip_norm, checkpoint_interval=cfg.checkpoint_interval,
        eval_interval=cfg.eval_interval, grad_accum_steps=cfg.gradient_accumulation_steps,
        optimizer=optimizer, model_for_clip=model, micro_step=micro_step, on_step=on_step,
        checkpoint_fn=save, eval_fn=evaluate, early_stopping_patience=cfg.early_stopping_patience,
    )
    if start_step < cfg.max_steps:  # финальное состояние тоже участвует в усреднении
        save(results["total_steps"] - 1, results["final_loss"])
    mlflow.end_run()

    state, used_steps = average_checkpoints(checkpoint_dir, config_hash, keep_last=KEEP_CHECKPOINTS)
    model.to("cpu").load_state_dict(state)
    output = save_model_package(model, config.model, paths.model_file(), tokenizer)
    logger.info("Модель (среднее по шагам %s) -> %s", used_steps, output)

    metrics = {
        "total_steps": results["total_steps"], "total_tokens": results["total_tokens"],
        "final_loss": results["final_loss"], "best_val_loss": results["best_val_loss"],
        "averaged_steps": used_steps,
    }
    return inputs, {"model": output}, metrics
