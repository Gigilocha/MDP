from datetime import datetime, timezone
from pathlib import Path
import hashlib


def build_tokenizer_manifest(
    *,
    config,
    sample_path: Path,
    actual_sample_chars: int,
    output_vocab_size: int,
    evaluation_metrics: dict | None = None,
    config_hash: str,
    sample_sources: dict | None = None,      
    timing: dict | None = None,             
    training_params: dict | None = None,    
) -> dict:
    """
    Создает манифест стадии обучения токенизатора.
    
    :param sample_sources: Словарь {source: chars} — сколько символов взяли из каждого источника
    :param timing: Словарь {started_at, finished_at, duration_seconds}
    :param training_params: Словарь с параметрами обучения (limit_alphabet, show_progress и т.д.)
    """
    languages = list(config.data.languages.keys())
    
    # Считаем хэш файла среза
    hasher = hashlib.sha256()
    with open(sample_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    sample_sha256 = hasher.hexdigest()
    
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "algorithm": "bpe",
        "library": "tokenizers",
        "type": "multilingual" if len(languages) > 1 else "monolingual",
        "languages": languages,
        "language_prop": {lang: cfg.share for lang, cfg in config.data.languages.items()},
        "vocab_size_requested": config.tokenizer.vocab_size,
        "vocab_size_actual": output_vocab_size,
        "sample_chars_requested": config.tokenizer.sample_chars,
        "sample_chars_actual": actual_sample_chars,
        "sample_sha256": sample_sha256,
        "special_tokens": config.tokenizer.special_tokens,
    }
    
    # НОВОЕ: источники среза
    if sample_sources:
        manifest["sample_sources"] = sample_sources
    
    # НОВОЕ: параметры обучения
    if training_params:
        manifest["training_params"] = training_params
    
    # Метрики оценки
    if evaluation_metrics:
        manifest["evaluation"] = evaluation_metrics
    
    # НОВОЕ: временные метки
    if timing:
        manifest["timing"] = timing
    
    return manifest