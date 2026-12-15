from pydantic import BaseModel, Field
from ..train_manifest import BaseStageManifest


# Манифест для Pre-Training стадии
class PTManifest(BaseStageManifest):
    stage: str = Field(default="pt")
    
    # Специфичные для PT поля
    context_length: int = 0
    weight_decay: float = 0.0
    warmup_steps: int = 0
    max_lr: float = 0.0
    min_lr: float = 0.0
    
    # Токены
    tokens_per_step: int = 0
    total_tokens_processed: int = 0