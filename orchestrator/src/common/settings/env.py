from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


# Настройки из .env
class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra='ignore'
    )

    # Директории 
    experiments_dir: Path
    dump_dir: Path
    data_dir: Path
    projects_dir: Path