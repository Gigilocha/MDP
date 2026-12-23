from pydantic import BaseModel
from functools import lru_cache
from pathlib import Path
import yaml

from common.settings.paths import PROJECT_ROOT
from common.settings.env import EnvSettings
from common.settings.configs.model_config import ModelConfig
from projects.llm.src.common.settings.training_config import TrainingConfig

class ExperimentConfig(BaseModel):
    env: EnvSettings
    model: ModelConfig
    training: TrainingConfig 

def _load_yaml_file(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

@lru_cache
def get_env_settings() -> EnvSettings:
    return EnvSettings()

@lru_cache(maxsize=3)
def get_config(stage: str = "pt") -> ExperimentConfig:
    env = get_env_settings()
    
    model_yaml = _load_yaml_file(env.model_config_path)
    training_yaml = _load_yaml_file(env.training_config_path)
    
    # Достаем нужную секцию (pt, sft, rlft)
    if stage in training_yaml:
        training_dict = training_yaml[stage]
    else:
        training_dict = training_yaml
        
    training_cfg = TrainingConfig(**training_dict)
    
    return ExperimentConfig(
        env=env,
        model=ModelConfig(**model_yaml),
        training=training_cfg,
    )