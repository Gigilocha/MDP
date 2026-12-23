import json
from pathlib import Path
from datetime import datetime


def atomic_write_json(path: Path, data: dict) -> None:
    """Атомарная запись JSON (через tmp-файл)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def write_manifest(path: Path, manifest: dict) -> None:
    """Обычная запись манифеста."""
    atomic_write_json(path, manifest)

def _row_size(row: dict) -> int:
    if "text" in row:
        return len(row["text"].encode("utf-8")) + 100
    chars = sum(len(m["content"].encode("utf-8")) for m in row.get("prompt", []))
    chars += len(row.get("chosen", "").encode("utf-8"))
    chars += len(row.get("rejected", "").encode("utf-8"))
    return chars + 100

