import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import json

from transformers import PreTrainedTokenizerFast

from common.settings.cli import parse_stage_argv, apply_env_overrides
from common.settings import get_config, get_env_settings
from common.monitoring.logger import init_logging, get_logger
from common.monitoring.idempotence import (
    build_step_config_hash,
    tokenizer_fingerprint,
    should_skip_step,
)
from common.monitoring.manifests.pipeline_manifest import load_step_manifest
from common.monitoring.manifests.dataset_manifest import build_dataset_manifest
from common.monitoring.manifests.writer import write_manifest
from common.settings.paths import stage_dir, step_manifest_path, tokenizer_dir, dataset_dir
from dataset.final_builder import build_final_dataset
from dataset.final_alignment import (
    build_final_alignment_dataset,
    collect_alignment_output_files,
)
from dataset.final_evaluate import verify_dataset_integrity


logger = get_logger(__name__)

SHUFFLE_BUFFER_SIZE = 10_000


def collect_output_files(dataset_dir: Path) -> dict:
    """Размеры data.bin / index.parquet по сплитам (LM-путь)."""
    splits: dict[str, dict] = {}
    total_bin = 0
    total_index = 0
    for bin_path in sorted(dataset_dir.rglob("data.bin")):
        split_key = bin_path.parent.relative_to(dataset_dir).as_posix()
        index_path = bin_path.parent / "index.parquet"
        bin_bytes = bin_path.stat().st_size
        index_bytes = index_path.stat().st_size if index_path.exists() else 0
        splits[split_key] = {
            "data_bin": bin_path.relative_to(dataset_dir).as_posix(),
            "data_bin_size_bytes": bin_bytes,
            "index_parquet_size_bytes": index_bytes,
        }
        total_bin += bin_bytes
        total_index += index_bytes
    if not splits:
        logger.warning("Не найдено ни одного data.bin в %s", dataset_dir)
    return {
        "data_bin_size_bytes": total_bin,
        "index_parquet_size_bytes": total_index,
        "splits": splits,
    }


def main(stage: str = "pt") -> int:
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    config = get_config(stage=stage)
    env = get_env_settings()
    root = env.output_dir
    base = env.output_dir

    tokenizer_manifest_path = env.stages_manifests_dir / "tokenizer_manifest.json"
    if not tokenizer_manifest_path.exists():
        raise RuntimeError(f"Манифест токенизатора не найден: {tokenizer_manifest_path}")

    tok_manifest = json.loads(tokenizer_manifest_path.read_text(encoding="utf-8"))
    if tok_manifest is None:
        raise RuntimeError("Манифест токенизатора не найден. Сначала собери токенизатор.")
    tok_fp = tokenizer_fingerprint(tok_manifest)

    config_hash = build_step_config_hash(stage, "dataset",
                                         data=config.data,
                                         tokenizer_fp=tok_fp)
    manifest_path = env.stages_manifests_dir / "dataset_manifest.json"

    if stage == "alignment":
        required = [base / "dataset" / s / "preferences.parquet" for s in ("train", "val")]
    else:
        required = [dataset_dir(base, s) / "data.bin" for s in ("train", "val")]
    if should_skip_step(manifest_path, config_hash, required_files=required):
        logger.info("Финальный датасет актуален — пропуск.")
        return 0

    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir(root))
    dataset_root = base / "dataset"

    if stage == "alignment":
        logger.info("=== Сборка TRAIN (пары) ===")
        train_actual, train_dist = build_final_alignment_dataset(
            base, "train", config.data.seed)
        logger.info("=== Сборка VAL (пары) ===")
        val_actual, val_dist = build_final_alignment_dataset(
            base, "val", config.data.seed)
        output_files = collect_alignment_output_files(dataset_root)
        data_format = "dpo_pairs"
        total_target = train_actual + val_actual
        train_target, val_target = train_actual, val_actual
        verify = False
    else:
        total_target = config.data.target_tokens
        val_target = int(total_target * config.data.val_split_ratio)
        train_target = total_target - val_target
        logger.info("=== Сборка TRAIN (target: %d) ===", train_target)
        train_actual, train_dist = build_final_dataset(
            tokenizer, base, "train", train_target,
            config.data.languages, config.data.context_length,
            buffer_size=SHUFFLE_BUFFER_SIZE,
        )
        logger.info("=== Сборка VAL (target: %d) ===", val_target)
        val_actual, val_dist = build_final_dataset(
            tokenizer, base, "val", val_target,
            config.data.languages, config.data.context_length,
            buffer_size=SHUFFLE_BUFFER_SIZE,
        )
        output_files = collect_output_files(dataset_root)
        data_format = "lm_packed"
        verify = True
        logger.info("=== Проверка целостности датасета ===")
        verify_dataset_integrity(dataset_root, "train", train_actual)
        verify_dataset_integrity(dataset_root, "val", val_actual)

    finished_at = datetime.now(timezone.utc)
    timing = {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": round(time.perf_counter() - t0, 2),
    }
    assembly_params = {
        "format": data_format,
        "weighted_round_robin": stage != "alignment",
        "shuffle_buffer_size": SHUFFLE_BUFFER_SIZE,
        "bos_token": tokenizer.bos_token,
        "eos_token": tokenizer.eos_token,
    }

    manifest = build_dataset_manifest(
        stage=stage,
        config_hash=config_hash,
        target_tokens=total_target,
        context_length=config.data.context_length,
        train_actual=train_actual,
        train_dist=train_dist,
        val_actual=val_actual,
        val_dist=val_dist,
        train_target=train_target,
        val_target=val_target,
        assembly_params=assembly_params,
        output_files=output_files,
        timing=timing,
    )
    write_manifest(manifest_path, manifest)
    logger.info("Готово за %.1fs! Манифест: %s",
                timing["duration_seconds"], manifest_path)
    return 0


if __name__ == "__main__":
    stage, args = parse_stage_argv("Сборка финального датасета")
    apply_env_overrides(args)
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    init_logging(log_level="DEBUG" if args.verbose else "INFO",
                 run_id=run_id, log_to_file=True)
    sys.exit(main(stage=stage))