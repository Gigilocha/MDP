from pydantic import BaseModel, Field

class GenerateConfig(BaseModel):
    seed: int = 42
    use_kv_cache: bool = False        # пока False, кэш на шаге 3
    do_sample: bool = True
    stop_tokens: list[str] = []       
    max_new_tokens: int = Field(128, ge=1)
    temperature: float = Field(0.7, gt=0)
    top_p: float = Field(0.9, gt=0, le=1)
    top_k: int = Field(50, ge=0)
    repetition_penalty: float = Field(1.1, gt=0)
    frequency_penalty: float = Field(0.0, ge=0)
    presence_penalty: float = Field(0.0, ge=0)