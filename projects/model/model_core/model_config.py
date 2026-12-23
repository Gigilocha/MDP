from __future__ import annotations
from typing import Annotated, Literal, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


# Базовый класс: отклонять неизвестные поля, чтобы раньше выявлять опечатки в YAML.
class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Схемы общих компонентов
# ---------------------------------------------------------------------------

#  
class RMSNormConfig(StrictConfig):
    type: Literal["rmsnorm"] = "rmsnorm"
    eps: float = Field(default=1e-6, gt=0)

#
class LayerNormConfig(StrictConfig):
    type: Literal["layernorm"] = "layernorm"
    eps: float = Field(default=1e-5, gt=0)
    elementwise_affine: bool = True

#
NormalizationConfig = Annotated[
    Union[RMSNormConfig, LayerNormConfig], Field(discriminator="type")
]

#
class RoPEConfig(StrictConfig):
    type: Literal["rope"] = "rope"
    theta: float = Field(default=10000.0, gt=0)

#
class NoPositionEncodingConfig(StrictConfig):
    type: Literal["none"] = "none"

#
PositionEncodingConfig = Annotated[
    Union[RoPEConfig, NoPositionEncodingConfig], Field(discriminator="type")
]


# ---------------------------------------------------------------------------
# Разделы конфигурации модели
# ---------------------------------------------------------------------------

class ModelSettings(StrictConfig):
    architecture: Literal["dense_type_1"] = "dense_type_1"
    hidden_size: int = Field(gt=0)
    num_layers: int = Field(gt=0)


class SequenceConfig(StrictConfig):
    max_length: int = Field(gt=0)


class TokenEmbeddingConfig(StrictConfig):
    type: Literal["learned"] = "learned"
    vocab_size: int = Field(gt=0)
    embedding_dim: int = Field(gt=0)


class EmbeddingsConfig(StrictConfig):
    token: TokenEmbeddingConfig


class BlockConfig(StrictConfig):
    norm_position: Literal["pre", "post"] = "pre"
    residual: Literal["standard"] = "standard"


class GQAConfig(StrictConfig):
    type: Literal["gqa"] = "gqa"
    num_heads: int = Field(gt=0)
    num_kv_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    qk_norm: NormalizationConfig | None = None

    @model_validator(mode="after")
    def validate_head_relationship(self) -> "GQAConfig":
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                "attention.num_heads must be divisible by attention.num_kv_heads"
            )
        return self


AttentionConfig = Annotated[GQAConfig, Field(discriminator="type")]


class SwiGLUConfig(StrictConfig):
    type: Literal["swiglu"] = "swiglu"
    intermediate_size: int = Field(gt=0)


MLPConfig = Annotated[SwiGLUConfig, Field(discriminator="type")]


class NormalizationsConfig(StrictConfig):
    attention: NormalizationConfig
    mlp: NormalizationConfig
    final: NormalizationConfig


class OutputConfig(StrictConfig):
    type: Literal["lm_head"] = "lm_head"
    tie_embeddings: bool = True


# Полная конфигурация архитектуры, используемая model_core
class ModelConfig(StrictConfig):
    model: ModelSettings
    sequence: SequenceConfig
    embeddings: EmbeddingsConfig
    position_encoding: PositionEncodingConfig | None = None
    block: BlockConfig = Field(default_factory=BlockConfig)
    attention: AttentionConfig
    mlp: MLPConfig
    normalizations: NormalizationsConfig
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def validate_architecture_dimensions(self) -> "ModelConfig":
        hidden_size = self.model.hidden_size
        embedding_dim = self.embeddings.token.embedding_dim

        # Текущая реализация DenseType1 передает эмбеддинги токенов напрямую в первый блок; в ней пока нет входной проекции.
        if embedding_dim != hidden_size:
            raise ValueError(
                "embeddings.token.embedding_dim must equal model.hidden_size "
                "until an input projection is implemented"
            )

        if self.output.tie_embeddings and embedding_dim != hidden_size:
            raise ValueError(
                "output.tie_embeddings requires embedding_dim == hidden_size "
                "for the current lm_head implementation"
            )

        if (
            self.position_encoding is not None
            and self.position_encoding.type == "rope"
            and self.attention.head_dim % 2 != 0
        ):
            raise ValueError("RoPE requires an even attention.head_dim")

        return self
