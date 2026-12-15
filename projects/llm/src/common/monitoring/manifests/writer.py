# src/common/monitoring/manifests/writer.py
import json
import os
from pathlib import Path
from pydantic import BaseModel


def atomic_write_json(path: Path, data: BaseModel) -> None:
    """Атомарная запись JSON через tmp + rename.

    Если процесс упадёт посередине — старый файл останется целым,
    tmp-файл можно безопасно удалить.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, path)   # атомарно на POSIX


def read_manifest[T: BaseModel](path: Path, model_cls: type[T]) -> T | None:
    """Читает манифест. Возвращает None, если файла нет или он битый."""
    if not path.exists():
        return None
    try:
        return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_final_manifest(stage_manifests: list[BaseModel], model_info: dict) -> "FinalManifest":
    """Собирает финальный манифест из стадийных.

    stage_manifests — [PTManifest, SFTManifest, RLFTManifest]
    model_info — {'model_type', 'hidden_size', ...} из конфига
    """
    from .stages.final import FinalManifest, StageSummary

    stages = []
    stage_details = {}
    total_tokens = 0
    total_hours = 0.0

    for m in stage_manifests:
        stages.append(m.stage)
        stage_details[m.stage] = StageSummary(
            tokens=m.total_tokens,
            steps=m.total_steps,
            duration_hours=m.duration_hours,
            final_metric=m.final_loss if hasattr(m, "final_loss") and m.final_loss is not None
                         else getattr(m, "final_reward", None),
        )
        total_tokens += m.total_tokens
        total_hours += m.duration_hours

    return FinalManifest(
        model_name=model_info.get("model_name", "unknown"),
        model_path=model_info.get("model_path", ""),
        model_type=model_info.get("model_type", ""),
        hidden_size=model_info.get("hidden_size", 0),
        num_layers=model_info.get("num_layers", 0),
        vocab_size=model_info.get("vocab_size", 0),
        total_tokens=total_tokens,
        total_training_hours=total_hours,
        stages=stages,
        stage_details=stage_details,
    )