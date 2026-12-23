from pydantic import BaseModel, Field
from ..train_manifest import BaseStageManifest


# Манифест для SFT стадии
class SFTManifest(BaseStageManifest):
    stage: str = Field(default="sft")
    
    # Специфичные для SFT поля
    num_epochs: int = 0
    max_seq_length: int = 0
    packing_enabled: bool = False
    
    # Качество данных
    avg_response_length: float = 0.0
    num_unique_prompts: int = 0