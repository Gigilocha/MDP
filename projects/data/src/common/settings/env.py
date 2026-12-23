from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import model_validator
from typing import Optional

class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra='ignore'
    )

    # Базовые пути (дефолтные)
    configs_dir: Path = Path("configs")
    output_dir: Path = Path("output")
    logs_dir: Path = Path("output/logs")
    
    # Пути для манифестов (оркестратор их переопределит)
    manifests_dir: Path = Path("output/manifests")
    stages_manifests_dir: Path = Path("output/manifests/stages")
    
    hf_token: str | None = None
    fasttext_lang_model: Path | None = None

    # Пути к конфигам (от оркестратора)
    cleaning_config: Path | None = None
    data_config: Path | None = None
    tokenizer_config: Path | None = None
    model_dir: Path | None = None

    @model_validator(mode="after")
    def check_paths(self):
        if self.cleaning_config is None:
            self.cleaning_config = self.configs_dir / "cleaning_configs" / "pt_cleaning.yaml"
        if self.data_config is None:
            self.data_config = self.configs_dir / "data_configs" / "pt_data.yaml"
        if self.tokenizer_config is None:
            self.tokenizer_config = self.configs_dir / "tokenizer_config.yaml"
        return self