import json
from pathlib import Path


def atomic_write_json(path: Path, data: dict) -> None:
    """Атомарная запись JSON (через tmp-файл)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def write_manifest(path: Path, manifest: dict) -> None:
    """Обычная запись манифеста."""
    atomic_write_json(path, manifest)