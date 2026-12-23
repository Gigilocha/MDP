# src/common/monitoring/schema.py
from dataclasses import dataclass, field
from typing import Literal


'''
schema.py (Схемы данных)

Что делает: Описывает структуры (StepEvent, EvalEvent, StageContext). Это просто датаклассы.

Роль: Единый язык общения. Тренировочный цикл создает StepEvent и кидает его в шину.
'''


Stage = Literal["pt", "sft", "rlft"]


# 
@dataclass(slots=True)
class StepEvent:
    stage: Stage
    step: int
    metrics: dict[str, float]
    weight: float = 1.0

#
@dataclass(slots=True)
class EvalEvent:
    stage: Stage
    step: int
    metrics: dict[str, float]
    split: str = "val"

# 
@dataclass(slots=True)
class StageContext:
    stage: Stage
    run_name: str
    config_hash: str
    total_steps: int
    total_tokens: int | None = None   # ← добавлено
    start_step: int = 0
    params: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)