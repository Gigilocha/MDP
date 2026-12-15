from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field


# Базовая модель манифеста стадии
class BaseStageManifest(BaseModel):
    stage: str
    timestamp: datetime = Field(default_factory=datetime.now)
    duration_hours: float = 0.0
    config_hash: str
    
    # Данные
    dataset_path: str
    total_tokens: int = 0
    total_samples: int = 0
    
    # Обучение
    total_steps: int = 0
    batch_size: int = 0
    learning_rate: float = 0.0
    gradient_accumulation_steps: int = 1
    
    # Метрики
    final_loss: float | None = None
    avg_loss: float | None = None
    avg_gradient_norm: float | None = None
    best_checkpoint: str | None = None


# Статистика по данным (переиспользуется)
class DataStats(BaseModel):
    total_tokens: int = 0
    total_samples: int = 0