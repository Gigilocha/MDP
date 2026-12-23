import sys
import time
from datetime import datetime, timezone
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
from common.monitoring.manifests.tokenized_manifest import build_tokenized_manifest
from common.monitoring.manifests.writer import write_manifest
from common.settings.paths import (
    stage_dir,
    step_manifest_path,
    tokenizer_dir,
    shard_glob_pattern,
)
from tokenizer.tokenize import run_tokenization
from tokenizer.tokenize_dpo import run_dpo_tokenization


logger = get_logger(__name__)


def main(stage: str = "pt") -> int:
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    config = get_config(stage=stage)
    env = get_env_settings()
    root = env.output_dir
    base = env.output_dir

    manifest_path = env.stages_manifests_dir / "tokenizer_manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Манифест токенизатора не найден: {manifest_path}")

    tok_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tok_manifest is None:
        raise RuntimeError("Манифест токенизатора не найден. Сначала собери токенизатор.")
    tok_fp = tokenizer_fingerprint(tok_manifest)

    config_hash = build_step_config_hash(stage, "tokenization",
                                         data=config.data,
                                         tokenizer_fp=tok_fp)
    manifest_path = env.stages_manifests_dir / "tokenized_manifest.json"
    tokenized_exists = any((base / "tokenized").rglob(shard_glob_pattern()))
    if should_skip_step(manifest_path, config_hash) and tokenized_exists:
        logger.info("Токенизация актуальна — пропуск.")
        return 0

    # Токенизатор лежит в папке data_for_llm (output_dir)
    tokenizer_path = tokenizer_dir(root)  
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)

    if stage == "alignment":
        logger.info("Запуск DPO-токенизации (stage=%s)...", stage)
        stats = run_dpo_tokenization(tokenizer, base, config)
        data_format = "dpo_pairs"
    else:
        logger.info("Запуск токенизации (stage=%s)...", stage)
        stats = run_tokenization(tokenizer, base, config)
        data_format = "lm_text"

    finished_at = datetime.now(timezone.utc)
    duration = time.perf_counter() - t0
    total_tokens = stats["train"]["total_tokens"] + stats["val"]["total_tokens"]
    timing = {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": round(duration, 2),
        "tokens_per_second": int(total_tokens / duration) if duration > 0 else 0,
    }

    manifest = build_tokenized_manifest(
        stage=stage,
        data_format=data_format,
        config_hash=config_hash,
        tokenizer_vocab_size=tokenizer.vocab_size,
        dtype=stats["dtype"],
        train_stats=stats["train"],
        val_stats=stats["val"],
        tokenizer_path=str(tokenizer_dir(root)),
        tokenizer_config_hash=tok_manifest.get("config_hash"),
        timing=timing,
    )
    write_manifest(manifest_path, manifest)
    logger.info("Готово за %.1fs! Манифест: %s", duration, manifest_path)
    return 0


if __name__ == "__main__":
    stage, args = parse_stage_argv("Токенизация очищенных данных")
    apply_env_overrides(args)
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    init_logging(log_level="DEBUG" if args.verbose else "INFO",
                 run_id=run_id, log_to_file=True)
    sys.exit(main(stage=stage))