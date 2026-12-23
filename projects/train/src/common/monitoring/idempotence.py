# src/common/monitoring/idempotence.py
import json
from pathlib import Path
import hashlib

from common.monitoring.manifests.writer import read_manifest
from common.monitoring.manifests.stages.pt import PTManifest 
from common.monitoring.manifests.stages.sft import SFTManifest
from common.monitoring.manifests.stages.rlft import RLFTManifest


MANIFEST_CLASSES = {
    "pt": PTManifest,
    "sft": SFTManifest,
    "rlft": RLFTManifest,
}


def get_hash_from_dict(data: dict) -> str:
    """Считает SHA256 от словаря (сериализует в JSON и хеширует)."""
    # sort_keys=True, чтобы порядок ключей не влиял на хеш
    json_str = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(json_str.encode()).hexdigest()


def should_skip_stage(manifest_path: Path, config_hash: str) -> bool:
    """Проверяет, был ли этап завершён с теми же параметрами."""
    manifest = read_manifest(manifest_path, MANIFEST_CLASSES.get(manifest_path.stem, PTManifest))
    if manifest is None:
        return False
    return manifest.config_hash == config_hash


def get_manifest_path(stage: str, output_dir: Path) -> Path:
    return output_dir / f"{stage}.json"


def get_latest_checkpoint(checkpoints_dir: Path) -> Path | None:
    """Находит последний чекпоинт по имени (checkpoint_N.pt)."""
    if not checkpoints_dir.exists():
        return None
    checkpoints = sorted(checkpoints_dir.glob("checkpoint_*.pt"))
    return checkpoints[-1] if checkpoints else None


def extract_step_from_checkpoint(path: Path) -> int:
    """Из checkpoint_1000.pt → 1000."""
    return int(path.stem.split("_")[-1])