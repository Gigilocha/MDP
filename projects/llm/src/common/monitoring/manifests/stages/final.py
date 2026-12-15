from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


# Краткое описание стадии в финальном манифесте
class StageSummary(BaseModel):
    tokens: int
    steps: int
    duration_hours: float
    final_metric: float | None = None  # loss для pt/sft, reward для rlft


# Финальный манифест модели
class FinalManifest(BaseModel):
    model_name: str
    created_at: datetime = Field(default_factory=datetime.now)
    model_path: str
    
    # Архитектура
    model_type: str
    hidden_size: int
    num_layers: int
    vocab_size: int
    
    # Общая статистика
    total_tokens: int
    total_training_hours: float
    stages: list[Literal["pt", "sft", "rlft"]]
    
    # Детали по стадиям
    stage_details: dict[str, StageSummary]
    
    # Оценка (опционально)
    perplexity: float | None = None
    benchmark_scores: dict[str, float] = Field(default_factory=dict)