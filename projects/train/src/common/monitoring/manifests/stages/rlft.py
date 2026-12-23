from pydantic import BaseModel, Field
from ..train_manifest import BaseStageManifest


# Манифест для RLFT стадии
class RLFTManifest(BaseStageManifest):
    stage: str = Field(default="rlft")
    
    # RL специфика
    algorithm: str = "ppo"  # ppo, dpo, kto, etc.
    kl_coeff: float = 0.0
    reward_model_path: str | None = None
    
    # RL метрики
    final_reward: float | None = None
    avg_reward: float | None = None
    avg_kl_divergence: float | None = None
    response_length_mean: float = 0.0