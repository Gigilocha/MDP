from pydantic import BaseModel


"""
Заметка:
    Конфигурация обучения для любой стадии (pt, sft, rlft)
"""


# Конфиг оптимизатора
class OptimizerConfig(BaseModel):
    type: str
    params: dict


# Конфигурация обучения
class TrainingConfig(BaseModel):
    max_len: int
    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    learning_rate: float
    warmup_steps: int
    min_learning_rate: float
    grad_clip_norm: float
    weight_decay: float
    early_stopping_patience: int | None = None
    eval_interval: int
    checkpoint_interval: int
    
    # Оптимизатор
    optimizer: OptimizerConfig
    
    # Для RLFT (опционально)
    beta: float | None = None          # DPO и RLVR

    # Только RLVR
    group_size: int = 8                # сколько ответов на одну задачу
    max_new_tokens: int = 128
    temperature: float = 1.0