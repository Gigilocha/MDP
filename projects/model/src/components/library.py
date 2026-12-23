import torch.nn as nn
from .attention import gqa, mha, mla
from .attention.registry import ATTENTION_REGISTRY
from .mlp.registry import MLP_REGISTRY
from .normalization import layernorm
from .normalization.registry import NORMALIZATION_REGISTRY
from .primitives.registry import PRIMITIVE_REGISTRY
from .embeddings.registry import EMBEDDING_REGISTRY

# side-effect импорты для регистрации компонентов
from .attention import mqa  # noqa: F401
from .mlp import swiglu  # noqa: F401
from .normalization import rmsnorm  # noqa: F401
from .primitives import rope  # noqa: F401
from .embeddings import learned  # noqa: F401


def build_normalization(cfg, dim: int) -> nn.Module:
    if cfg is None:
        return nn.Identity()
    cls = NORMALIZATION_REGISTRY[cfg.type]
    kwargs = {"eps": cfg.eps}
    # LayerNormConfig имеет elementwise_affine, RMSNormConfig — нет
    if getattr(cfg, "elementwise_affine", None) is not None:
        kwargs["elementwise_affine"] = cfg.elementwise_affine
    return cls(dim, **kwargs)


def build_position_encoding(cfg, head_dim: int, max_length: int):
    if cfg is None or cfg.type == "none":
        return None
    cls = PRIMITIVE_REGISTRY[cfg.type]
    return cls(head_dim, cfg.theta, max_length)


def build_attention(cfg, hidden_size: int, rope: nn.Module | None):
    cls = ATTENTION_REGISTRY[cfg.type]
    q_norm = build_normalization(cfg.qk_norm, cfg.head_dim) if cfg.qk_norm is not None else None
    k_norm = build_normalization(cfg.qk_norm, cfg.head_dim) if cfg.qk_norm is not None else None
    return cls(
        hidden_size=hidden_size,
        head_dim=cfg.head_dim,
        num_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        q_norm=q_norm,
        k_norm=k_norm,
        rope=rope,
    )


def build_mlp(cfg, hidden_size: int) -> nn.Module:
    cls = MLP_REGISTRY[cfg.type]
    return cls(hidden_size, cfg.intermediate_size)


def build_embedding(cfg) -> nn.Module:
    cls = EMBEDDING_REGISTRY[cfg.type]
    return cls(cfg.vocab_size, cfg.embedding_dim)


__all__ = [
    "ATTENTION_REGISTRY",
    "MLP_REGISTRY",
    "NORMALIZATION_REGISTRY",
    "PRIMITIVE_REGISTRY",
    "EMBEDDING_REGISTRY",
    "build_normalization",
    "build_position_encoding",
    "build_attention",
    "build_mlp",
    "build_embedding",
]