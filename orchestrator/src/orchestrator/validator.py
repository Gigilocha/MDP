import json
import hashlib
from pathlib import Path

def get_config_hash(orch_config) -> str:
    """Считает хеш конфига оркестратора (для идемпотентности)."""
    config_str = json.dumps(orch_config.model_dump(mode='json'), sort_keys=True)
    return hashlib.sha256(config_str.encode()).hexdigest()

def check_manifest_exists(manifest_path: Path) -> bool:
    """Проверяет, есть ли манифест и успешен ли он."""
    if not manifest_path.exists():
        return False
        
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Проверяем статус (если проект упал, манифест может быть, но статус failed)
            return data.get("status") == "completed"
    except Exception:
        return False

def should_skip_project(project_name: str, stage: str, exp_dir: Path, config_hash: str) -> bool:
    """
    Проверяет, можно ли пропустить проект (идемпотентность).
    Смотрит на манифест проекта в папке эксперимента.
    """
    # Путь к манифесту проекта (например, my_experiments/exp/run_1/manifests/pt/llm_manifest.json)
    manifest_dir = exp_dir / "manifests" / stage
    manifest_path = manifest_dir / f"{project_name}_manifest.json"
    
    if not check_manifest_exists(manifest_path):
        return False
        
    # Дополнительно можно проверить хеш конфига внутри манифеста
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            saved_hash = data.get("config_hash")
            if saved_hash and saved_hash != config_hash:
                print(f"  ⚠ Конфиг изменился для {project_name}. Перезапуск.")
                return False
    except Exception:
        return False
        
    return True