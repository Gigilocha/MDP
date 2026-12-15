from pydantic import BaseModel


"""
Заметка:
    Конфиг модели
"""


# Параметры модели
class ModelParams(BaseModel):
    architecture: str = "dense_type_1"
    hidden_size: int
    num_layers: int
    vocab_size: int
    max_position_embeddings: int
    norm_eps: float
    tie_word_embeddings: bool


# Параметры механизма внимания
class AttentionConfig(BaseModel):
    type: str                  
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    use_qk_norm: bool
    qk_norm_eps: float


# Параметры полно связного слоя
class MLPConfig(BaseModel):
    type: str               
    intermediate_size: int


# Параметры нормализации
class NormalizationConfig(BaseModel):    
    type: str 
    eps: float


# Общий конфиг
class ModelConfig(BaseModel):
    model: ModelParams
    attention: AttentionConfig
    mlp: MLPConfig
    normalization: NormalizationConfig  #