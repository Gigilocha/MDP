"""Конфиги оценки одной стадии."""
from pathlib import Path

import yaml
from pydantic import BaseModel

from .configs.benchmark import BenchmarkConfig
from .configs.evaluation import RULES, PTEvalRules
from .configs.generate import GenerateConfig
from .paths import Paths


class Config(BaseModel):
    generate: GenerateConfig
    benchmarks: BenchmarkConfig
    rules: PTEvalRules


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def get_config(paths: Paths) -> Config:
    stage = paths.stage
    rules = RULES[stage](**_load(paths.config_dir / f"{stage}.yaml")[f"{stage}_eval"])
    return Config(
        generate=GenerateConfig(**_load(paths.config_dir / "generate.yaml")["generate"]),
        benchmarks=BenchmarkConfig(**_load(paths.config_dir / "benchmarks.yaml")["benchmark"]),
        rules=rules,
    )
