from datetime import datetime, timezone


def build_tokenized_manifest(
    *,
    config_hash: str,
    tokenizer_vocab_size: int,
    dtype: str,
    train_stats: dict,
    val_stats: dict,
    stage: str | None = None,
    data_format: str | None = None,
    tokenizer_path: str | None = None,
    tokenizer_config_hash: str | None = None,
    timing: dict | None = None,
    filtering: dict | None = None,
) -> dict:
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "dtype": dtype,
        "train": train_stats,
        "val": val_stats,
    }
    if stage:
        manifest["stage"] = stage
    if data_format:
        manifest["data_format"] = data_format
    if tokenizer_path:
        manifest["tokenizer"] = {
            "path": tokenizer_path,
            "vocab_size": tokenizer_vocab_size,
        }
        if tokenizer_config_hash:
            manifest["tokenizer"]["config_hash"] = tokenizer_config_hash
    if timing:
        manifest["timing"] = timing
    if filtering:
        manifest["filtering"] = filtering
    return manifest