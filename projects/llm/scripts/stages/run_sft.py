import math
import time
from pathlib import Path
import torch
import numpy as np
import mlflow
from torch.utils.data import DataLoader

from common.settings.device import resolve_device, get_device_info
from model.utils.builder import build_model
from model.utils.packager import save_model_package
from train.optimizers import build_optimizer
from train.checkpoint import (
    save_checkpoint, load_checkpoint, find_latest_checkpoint,
    cleanup_old_checkpoints,
)
from train.sft.train_step import sft_train_step
from train.sft.eval_step import sft_eval_step
from train.loop import run_training_loop
from train.checkpoint import find_best_checkpoint
from dataloader.sft_dataloader import SFTDataset, sft_collate_fn

from common.monitoring.manifests.stages.sft import SFTManifest
from common.monitoring.manifests.writer import atomic_write_json
from common.monitoring.idempotence import get_manifest_path
from common.monitoring.mlflow import setup_mlflow

from transformers import PreTrainedTokenizerFast

def run_sft(config, config_hash: str, logger):
    env = config.env
    device = resolve_device()
    logger.info(f"Device: {get_device_info(device)}")

    # 1. Модель (загружаем из чекпоинта PT)
    model = build_model(config)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {total_params / 1e6:.2f}M parameters")

    # 2. Оптимизатор
    optimizer = build_optimizer(config, model)

    # 3. Даталоадеры (SFT)
    train_ds = SFTDataset(
        bin_path=config.env.input_dir / "dataset" / "train" / "data.bin",
        parquet_path=config.env.input_dir / "dataset" / "train" / "index.parquet",
        max_len=config.training.max_len,
        dtype=np.int16,
    )
    train_loader = DataLoader(
        train_ds, batch_size=config.training.batch_size,
        shuffle=True, num_workers=4, pin_memory=True,
        collate_fn=sft_collate_fn,
    )
    
    val_ds = SFTDataset(
        bin_path=config.env.input_dir / "dataset" / "val" / "data.bin",
        parquet_path=config.env.input_dir / "dataset" / "val" / "index.parquet",
        max_len=config.training.max_len,
        dtype=np.int16,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.training.batch_size,
        shuffle=False, num_workers=2, pin_memory=True,
        collate_fn=sft_collate_fn,
    )

    # 4. Восстановление (SFT чекпоинты)
    checkpoint_dir = env.checkpoints_dir
    start_step = 0
    last_ckpt = find_latest_checkpoint(checkpoint_dir)
    if last_ckpt:
        logger.info(f"Resuming from step {last_ckpt}")
        load_checkpoint(checkpoint_dir, last_ckpt, model, optimizer, device)
        start_step = last_ckpt

    # 5. MLflow
    setup_mlflow(env, config, "sft_run")

    # 6. Функции для loop
    data_iter = iter(train_loader)
    def micro_step():
        nonlocal data_iter
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)
        batch = {k: v.to(device) for k, v in batch.items()}
        return sft_train_step(model, batch, config.training.gradient_accumulation_steps)

    def on_step(step, loss, lr, grad_norm, elapsed, metrics):
        if step % 10 == 0:
            tokens_sec = metrics.get("tokens", 0) / elapsed if elapsed > 0 else 0
            logger.info(f"Step {step} | loss={loss:.4f} | lr={lr:.2e} | grad={grad_norm:.2f} | {tokens_sec:.0f} tok/s")
        if step % 10 == 0:
            mlflow.log_metrics({"train_loss": loss, "lr": lr, "grad_norm": grad_norm}, step=step)

    def checkpoint_fn(step, loss, is_best=False):
        save_checkpoint(model, optimizer, step, loss, checkpoint_dir, is_best=is_best)
        cleanup_old_checkpoints(checkpoint_dir, keep_last=10)
        logger.info(f"Checkpoint saved: step {step}" + (" (BEST)" if is_best else ""))

    def eval_fn(step):
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i > 50: break
                batch = {k: v.to(device) for k, v in batch.items()}
                loss, metrics = sft_eval_step(model, batch)
                total_loss += loss
                total_tokens += metrics.get("tokens", 0)
        avg_loss = total_loss / min(len(val_loader), 50)
        perplexity = math.exp(avg_loss)
        logger.info(f"Eval @{step} | val_loss={avg_loss:.4f} | perplexity={perplexity:.2f}")
        mlflow.log_metrics({"val_loss": avg_loss, "perplexity": perplexity}, step=step)
        model.train()
        return avg_loss

    # 7. Запуск
    logger.info(f"Training from {start_step} to {config.training.max_steps}...")
    start_time = time.time()
    
    results = run_training_loop(
        start_step=start_step,
        max_steps=config.training.max_steps,
        warmup_steps=config.training.warmup_steps,
        learning_rate=config.training.learning_rate,
        min_learning_rate=config.training.min_learning_rate,
        grad_clip_norm=config.training.grad_clip_norm,
        checkpoint_interval=config.training.checkpoint_interval,
        eval_interval=config.training.eval_interval,
        grad_accum_steps=config.training.gradient_accumulation_steps,
        optimizer=optimizer,
        model_for_clip=model,
        micro_step=micro_step,
        on_step=on_step,
        checkpoint_fn=checkpoint_fn,
        eval_fn=eval_fn,
        early_stopping_patience=config.training.early_stopping_patience,
    )
    
    elapsed_hours = (time.time() - start_time) / 3600
    mlflow.end_run()
    logger.info("Training completed!")

    # 8. Манифест
    manifest = SFTManifest(
        config_hash=config_hash,
        dataset_path=str(env.input_dir / "dataset"),
        total_tokens=results["total_tokens"],
        total_steps=results["total_steps"],
        final_loss=results["final_loss"],
        duration_hours=elapsed_hours,
        batch_size=config.training.batch_size,
        learning_rate=config.training.learning_rate,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        context_length=config.training.max_len,
        weight_decay=config.training.weight_decay,
        warmup_steps=config.training.warmup_steps,
        max_lr=config.training.learning_rate,
        min_lr=config.training.min_learning_rate,
        total_tokens_processed=results["total_tokens"],
        num_epochs=1,
        max_seq_length=config.training.max_len,
        packing_enabled=False,
        avg_response_length=0.0,
        num_unique_prompts=0,
    )

    # 9. Загрузка токенизатора
    tokenizer_dir = (env.input_dir / "tokenizer").resolve()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        str(tokenizer_dir).replace("\\", "/"), local_files_only=True
    )

    # 10. Упаковка модели (веса + токенизатор + конфиг) в папку эксперимента
    best_path = find_best_checkpoint(checkpoint_dir)
    if best_path:
        state_dict = torch.load(best_path, map_location="cpu")
        model.load_state_dict(state_dict["model_state_dict"])
        logger.info("Загружен лучший чекпоинт для упаковки.")

    save_dir = env.model_assembly_dir / "pt"
    save_model_package(
        model=model,
        tokenizer=tokenizer,
        model_config=config.model.model_dump(),
        save_dir=save_dir,
    )
    logger.info(f"Модель упакована в {save_dir}")

    manifest_path = get_manifest_path("sft", env.manifests_dir)
    atomic_write_json(manifest_path, manifest)
    logger.info(f"Manifest saved to {manifest_path}")