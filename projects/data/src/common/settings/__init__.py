from functools import lru_cache
import yaml
from pathlib import Path
from pydantic import BaseModel
from common.settings.paths import PROJECT_ROOT
from common.settings.env import EnvSettings
from common.settings.configs.cleaning_config import CleaningConfig
from common.settings.configs.tokenizer_config import TokenizerConfig
from common.settings.configs.data_config import DataConfig

class Config(BaseModel):
    env: EnvSettings
    data: DataConfig
    cleaning: CleaningConfig
    tokenizer: TokenizerConfig

def _load_yaml_file(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

@lru_cache
def get_env_settings() -> EnvSettings:
    return EnvSettings()

@lru_cache(maxsize=3)
def get_config(stage: str = "pt") -> Config:
    env = get_env_settings()
    
    # Если оркестратор передал пути — берем их. Иначе — дефолт.
    cleaning_path = env.cleaning_config or (env.configs_dir / f"cleaning_configs/{stage}_cleaning.yaml")
    data_path = env.data_config or (env.configs_dir / f"data_configs/{stage}_data.yaml")
    tokenizer_path = env.tokenizer_config or (env.configs_dir / "tokenizer_config.yaml")
    
    cleaning_yaml = _load_yaml_file(cleaning_path)
    data_yaml = _load_yaml_file(data_path)
    tokenizer_yaml = _load_yaml_file(tokenizer_path)
    
    return Config(
        env=env,
        data=DataConfig(**data_yaml.get(stage, {})),
        cleaning=CleaningConfig(**cleaning_yaml.get(stage, {})),
        tokenizer=TokenizerConfig(**tokenizer_yaml),
    )