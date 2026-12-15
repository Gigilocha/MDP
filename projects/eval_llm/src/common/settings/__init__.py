from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from .env import EnvSettings
from .configs.generate import GenerateConfig
from .configs.benchmark import BenchmarkConfig
from .configs.evaluation import EvaluationRules
from .configs.comparison import ComparisonConfig

Stage = Literal["pt", "sft", "alignment"]


class Config(BaseModel):
    env: EnvSettings
    generate: GenerateConfig
    benchmarks: BenchmarkConfig
    evaluation: EvaluationRules
    comparison: ComparisonConfig | None = None


def _load_yaml(path: Path, optional: bool = False) -> dict:
    if not path.exists():
        if optional:
            return {}
        raise FileNotFoundError(f"Конфиг не найден: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=3)
def get_config(stage: Stage) -> Config:
    env = EnvSettings()

    # Берем пути из env (которые передал оркестратор)
    generate_yaml = _load_yaml(env.generate_config)
    bench_yaml = _load_yaml(env.benchmark_config)
    eval_yaml = _load_yaml(env.evaluation_config)
    
    # Comparison опционален (если файл не передан, берем дефолт)
    comparison_path = getattr(env, "comparison_config", None)
    if comparison_path is None:
        comparison_path = env.configs_dir / "comparison_config.yaml"
    comparison_yaml = _load_yaml(comparison_path, optional=True)

    return Config(
        env=env,
        generate=GenerateConfig(**generate_yaml.get("generate", {})),
        benchmarks=BenchmarkConfig(**bench_yaml.get("benchmark", {})),
        evaluation=EvaluationRules(**eval_yaml.get(f"{stage}_eval", {})),
        comparison=(ComparisonConfig(**comparison_yaml["comparison"])
                    if comparison_yaml.get("comparison") else None),
    )