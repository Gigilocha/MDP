import sys
import time
from datetime import datetime, timezone

from datasets import Dataset

from common.settings.cli import parse_stage_argv, apply_env_overrides
from common.settings import get_config, get_env_settings
from common.monitoring.logger import get_logger
from common.monitoring.idempotence import build_step_config_hash, should_skip_step
from common.settings.paths import (
    stage_dir,
    step_manifest_path,
    tokenizer_dir,
    tokenizer_sample_dir,
    shard_glob_pattern,
)
from common.monitoring.manifests.tokenizer_manifest import build_tokenizer_manifest
from common.monitoring.manifests.writer import write_manifest
from dataset.io.slicer import build_tokenizer_sample
from tokenizer.tokenizer import train_tokenizer, save_tokenizer
from tokenizer.evaluate import evaluate_tokenizer


logger = get_logger(__name__)

# Маркеры ролей SFT должны существовать ДО обучения, иначе разобьются как текст
REQUIRED_SPECIAL_TOKENS = {"<|user_start|>", "<|assistant_start|>", "<|assistant_end|>"}


def main(stage: str = "pt") -> int:
    # Токенизатор общий: срез всегда из PT, артефакты и манифест — на корне.
    # stage принимается только для единообразия сигнатур оркестратора.
    config = get_config(stage="pt")
    env = get_env_settings()
    root = env.output_dir
    base_pt = env.output_dir

    manifest_path = env.stages_manifests_dir / "tokenizer_manifest.json"
    config_hash = build_step_config_hash("pt", "tokenizer",
                                         data=config.data,
                                         cleaning=config.cleaning)
    if should_skip_step(manifest_path, config_hash,
                        required_files=[tokenizer_dir(root) / "tokenizer.json"]):
        logger.info("Токенизатор актуален — пропуск.")
        return 0

    cleaned_pt = base_pt / "cleaned"
    if not any(cleaned_pt.rglob(shard_glob_pattern())):
        raise RuntimeError(
            f"Нет очищенных шардов PT в {cleaned_pt}. Сначала собери стадию pt."
        )

    missing = REQUIRED_SPECIAL_TOKENS - set(config.tokenizer.special_tokens.values())
    if missing:
        raise ValueError(f"В special_tokens не хватает маркеров ролей: {sorted(missing)}")

    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    logger.info("1. Сбор среза для токенизатора (из PT)...")
    texts, sample_sources = build_tokenizer_sample(config, base_pt)
    total_chars = sum(len(t) for t in texts)
    sample_dir = tokenizer_sample_dir(root)
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / "sample.parquet"
    Dataset.from_dict({"text": texts}).to_parquet(sample_path)
    t1 = time.perf_counter()
    logger.info("   срез собран за %.1fs, %d символов из %d источников",
                t1 - t0, total_chars, len(sample_sources))

    logger.info("2. Обучение токенизатора...")
    tokenizer = train_tokenizer(iter(texts), config.tokenizer)
    out_dir = tokenizer_dir(root)
    t2 = time.perf_counter()
    logger.info("   токенизатор обучен за %.1fs", t2 - t1)

    logger.info("3. Сохранение токенизатора...")
    save_tokenizer(tokenizer, out_dir)

    logger.info("4. Оценка токенизатора...")
    eval_metrics = evaluate_tokenizer(tokenizer, texts)
    logger.info("   compression_ratio=%s tokens_per_word=%s",
                eval_metrics["compression_ratio"], eval_metrics["tokens_per_word"])

    finished_at = datetime.now(timezone.utc)
    timing = {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": round(time.perf_counter() - t0, 2),
    }

    manifest = build_tokenizer_manifest(
        config=config,
        sample_path=sample_path,
        actual_sample_chars=total_chars,
        output_vocab_size=tokenizer.vocab_size,
        config_hash=config_hash,          # та же формула, что в pipeline.get_step_hash
        evaluation_metrics=eval_metrics,
        sample_sources=sample_sources,
        timing=timing,
    )
    write_manifest(manifest_path, manifest)
    logger.info("Готово за %.1fs! Манифест: %s", timing["duration_seconds"], manifest_path)
    return 0


if __name__ == "__main__":
    stage, args = parse_stage_argv("Обучение общего токенизатора")
    apply_env_overrides(args)
    sys.exit(main(stage=stage))