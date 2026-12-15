from datetime import datetime, timezone


def normalize_sources(dist: dict | None) -> dict:
    """
    Приводит распределение к плоскому виду {source: {tokens, docs}}.

    build_final_dataset может вернуть как плоский словарь, так и обёртку
    {"actual_tokens": int, "distribution": {...}} — разворачиваем её и
    отбрасываем служебные скалярные поля.
    """
    if not isinstance(dist, dict):
        return {}
    for key in ("distribution", "sources"):
        inner = dist.get(key)
        if isinstance(inner, dict):
            return normalize_sources(inner)
    return {k: v for k, v in dist.items() if isinstance(v, dict)}


def build_dataset_manifest(
    *,
    stage: str,
    config_hash: str,
    target_tokens: int,
    context_length: int,
    train_actual: int,
    train_dist: dict,
    val_actual: int,
    val_dist: dict,
    train_target: int | None = None,      
    val_target: int | None = None,        
    assembly_params: dict | None = None,
    output_files: dict | None = None,
    timing: dict | None = None,
    filtering: dict | None = None,
) -> dict:
    """Создает манифест стадии сборки финального датасета."""
    manifest = {
        "stage": stage,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "target_tokens": target_tokens,
        "context_length": context_length,
        "train": {
            "actual_tokens": train_actual,
            "sources": normalize_sources(train_dist),  
        },
        "val": {
            "actual_tokens": val_actual,
            "sources": normalize_sources(val_dist),     
        },
    }

    if train_target is not None:
        manifest["train"]["target_tokens"] = train_target
    if val_target is not None:
        manifest["val"]["target_tokens"] = val_target

    if assembly_params:
        manifest["assembly_params"] = assembly_params
    if output_files:
        manifest["output_files"] = output_files
    if timing:
        manifest["timing"] = timing
    if filtering:
        manifest["filtering"] = filtering

    return manifest