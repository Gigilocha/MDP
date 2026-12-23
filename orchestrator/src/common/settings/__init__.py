from functools import lru_cache
import yaml
from pydantic import BaseModel
from pathlib import Path

from .env import EnvSettings
from common.settings.configs.orchestrator_config import OrchConfig
from .path import PROJECT_ROOT

class Config(BaseModel):
    env: EnvSettings
    orch: OrchConfig

@lru_cache
def get_env_settings() -> EnvSettings:
    return EnvSettings()

def get_config(experiment_name: str) -> Config:
    """
    Загружает конфиг для конкретного эксперимента.
    Ищет файл в my_experiments/{experiment_name}/configs/projects_orchestrator_config.yaml
    """
    env = get_env_settings()
    
    # Путь к конфигу в папке эксперимента
    config_path = env.experiments_dir / experiment_name / "configs" / "projects_orchestrator_config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Конфиг оркестратора не найден: {config_path}")
        
    with open(config_path, "r", encoding="utf-8") as f:
        orch_yaml = yaml.safe_load(f)
        
    return Config(
        env=env,
        orch=OrchConfig(**orch_yaml)
    )