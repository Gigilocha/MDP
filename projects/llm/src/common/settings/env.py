from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import model_validator


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra='ignore'
    )
    configs_dir: Path = Path("configs")

    # Входные данные
    input_dir: Path = Path("input")

    # Выходные данные
    output_dir: Path = Path("output")

    # Опциональные (передает оркестратор)
    model_config_path: Path | None = None
    training_config_path: Path | None = None
    mlflow_dir: Path | None = None
    logs_dir: Path | None = None
    checkpoints_dir: Path | None = None
    manifests_dir: Path | None = None
    model_assembly_dir: Path | None = None

    @model_validator(mode="after")
    def check_paths(self):
        if self.model_config_path is None:
            self.model_config_path = self.configs_dir / "model_config.yaml"
        if self.training_config_path is None:
            self.training_config_path = self.configs_dir / "training_config.yaml"
        if self.mlflow_dir is None:
            self.mlflow_dir = self.output_dir / "mlflow"
        if self.logs_dir is None:
            self.logs_dir = self.output_dir / "logs"
        if self.checkpoints_dir is None:
            self.checkpoints_dir = self.output_dir / "checkpoints"
        if self.model_assembly_dir is None:
            self.model_assembly_dir = self.output_dir / "model_assembly"
        return self