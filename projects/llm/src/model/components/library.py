from .attention.registry import ATTENTION_REGISTRY
from .mlp.registry import MLP_REGISTRY
from .normalization.registry import NORMALIZATION_REGISTRY
from .primitives.registry import PRIMITIVE_REGISTRY

from .attention import gqa
from .mlp import swiglu
from .normalization import rmsnorm
from .primitives import rope


"""
Заметка:
    Библиотека компонентов - хранит ключи к компонентам
"""


# Библиотека компонентов
__all__ = [
    "ATTENTION_REGISTRY",
    "MLP_REGISTRY",
    "NORMALIZATION_REGISTRY",
    "PRIMITIVE_REGISTRY",
]