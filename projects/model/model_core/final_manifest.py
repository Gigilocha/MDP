"""Итоговый манифест проекта: единственное, что читает оркестратор."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def write_final_manifest(path: Path, *, project: str, stage: str, status: str,
                         inputs: dict | None = None, outputs: dict | None = None,
                         metrics: dict | None = None, error: str | None = None) -> None:
    data = {
        "project": project,
        "stage": stage,
        "status": status,
        "config_hash": os.environ.get("MDP_CONFIG_HASH"),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {k: str(v) for k, v in (inputs or {}).items()},
        "outputs": {k: str(v) for k, v in (outputs or {}).items()},
        "metrics": metrics or {},
        "error": error,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)
