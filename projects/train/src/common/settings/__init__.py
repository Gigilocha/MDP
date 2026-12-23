"""Конфиг одной стадии обучения."""
import json

import yaml
from pydantic import BaseModel

from model_core import ModelConfig

from .paths import Paths
from .training_config import TrainingConfig


class ExperimentConfig(BaseModel):
    model: ModelConfig
    training: TrainingConfig


def get_config(paths: Paths) -> ExperimentConfig:
    model_path = paths.work_dir("model") / "config.json"
    training_path = paths.config_dir / f"{paths.stage}.yaml"
    training = yaml.safe_load(training_path.read_text(encoding="utf-8"))
    return ExperimentConfig(
        model=ModelConfig.model_validate(json.loads(model_path.read_text(encoding="utf-8"))),
        training=TrainingConfig(**training[paths.stage]),
    )
