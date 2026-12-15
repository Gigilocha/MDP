from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import model_validator

class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra='ignore'
    )

    # Базовые директории (дефолты)
    configs_dir: Path = "configs"
    evaluation_configs_dir: Path = "configs/evaluation_configs"
    
    input_dir: Path = "input"
    model_dir: Path = "output/model_assembly"
    prompts_dir: Path = "input/prompts"
    
    output_dir: Path = "output"
    log_dir: Path = "output/logs"
    manifests_dir: Path = "output/manifests"

    # Опциональные пути к конкретным конфигам (передает оркестратор)
    evaluation_config: Path | None = None
    benchmark_config: Path | None = None
    generate_config: Path | None = None
    val_bin_path: Path | None = None

    @model_validator(mode="after")
    def check_paths(self):
        # Если оркестратор не передал, берем дефолтные из папки конфигов
        if self.evaluation_config is None:
            self.evaluation_config = self.configs_dir / "evaluation_configs" / "pt_eval_config.yaml"
        if self.benchmark_config is None:
            self.benchmark_config = self.configs_dir / "benchmarks_config.yaml"
        if self.generate_config is None:
            self.generate_config = self.configs_dir / "generate_config.yaml"
        return self