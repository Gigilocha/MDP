from pathlib import Path
from typing import Iterable, Any
import json
import hashlib
from datetime import datetime, timezone
from pydantic import BaseModel

from common.settings.paths import LAYOUT_VERSION, success_marker_path


def _unwrap(obj: Any) -> Any:
    """Рекурсивно разворачивает Pydantic/Path/set в JSON-совместимые типы."""
    if isinstance(obj, BaseModel):
        return _unwrap(obj.model_dump(mode="json"))
    if isinstance(obj, dict):
        return {k: _unwrap(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_unwrap(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_unwrap(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def get_config_hash(config: Any, section_names: list[str] | None = None) -> str:
    config_dict = _unwrap(config)
    if section_names:
        config_dict = {key: config_dict.get(key) for key in section_names}
    config_str = json.dumps(config_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(config_str.encode("utf-8")).hexdigest()


# ---------- составы хешей ----------

def build_resource_hash(source_cfg, *, budget_chars: int, val_split_ratio: float,
                        split_salt: str, seed: int) -> str:
    """Всё, что влияет на выход источника: конфиг + бюджет + разбиение."""
    return get_config_hash({
        "source": source_cfg,
        "budget_chars": budget_chars,
        "val_split_ratio": val_split_ratio,
        "split_salt": split_salt,
        "seed": seed,
        "layout": LAYOUT_VERSION,
    })


def build_cleaning_hash(rules_cfg, language: str) -> str:
    """language важен: Cleaner подставляет expected_lang в language_id."""
    return get_config_hash({"rules": rules_cfg, "language": language, "layout": LAYOUT_VERSION})


def tokenizer_fingerprint(tokenizer_manifest: dict) -> str:
    """Идентичность артефакта токенизатора для downstream-шагов."""
    return get_config_hash({
        "vocab_size": tokenizer_manifest.get("vocab_size_actual"),
        "special_tokens": tokenizer_manifest.get("special_tokens"),
        "sample_sha256": tokenizer_manifest.get("sample_sha256"),
        "config_hash": tokenizer_manifest.get("config_hash"),
    })


def build_step_config_hash(stage: str, step: str, *, data=None, cleaning=None,
                           tokenizer_fp: str | None = None, extra: dict | None = None) -> str:
    payload = {"stage": stage, "step": step, "layout": LAYOUT_VERSION}
    if data is not None:
        payload["data"] = data
    if cleaning is not None:
        payload["cleaning"] = cleaning
    if tokenizer_fp is not None:
        payload["tokenizer"] = tokenizer_fp
    if extra:
        payload["extra"] = extra
    return get_config_hash(payload)


# ---------- атомарная запись ----------

def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_manifest(path: Path, manifest: dict) -> None:
    _atomic_write_json(path, manifest)


def write_success_marker(base_dir: Path, lang: str, source_name: str, split: str,
                         resource_hash: str, cleaning_hash: str, stats: dict | None = None) -> None:
    """Вызывать ТОЛЬКО после flush() обоих Writer'ов."""
    data = {
        "resource_hash": resource_hash,
        "cleaning_hash": cleaning_hash,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if stats:
        data["stats"] = stats
    _atomic_write_json(success_marker_path(base_dir, lang, source_name, split), data)


def read_success_marker(base_dir: Path, lang: str, source_name: str, split: str) -> dict | None:
    path = success_marker_path(base_dir, lang, source_name, split)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None      # битый маркер = недоверенный маркер


def should_skip_source(base_dir: Path, lang: str, source_name: str, split: str,
                       resource_hash: str, cleaning_hash: str) -> bool:
    data = read_success_marker(base_dir, lang, source_name, split)
    if data is None:
        return False
    return (data.get("resource_hash") == resource_hash
            and data.get("cleaning_hash") == cleaning_hash)


def should_skip_step(manifest_path: Path, config_hash: str,
                     required_files: Iterable[Path] = ()) -> bool:
    """Хеш совпал И артефакты на месте. Манифест-призрак больше не пройдёт."""
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    if manifest.get("config_hash") != config_hash:
        return False
    return all(Path(p).exists() for p in required_files)