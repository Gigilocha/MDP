import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import BlockMask
# Импорты проекта
from projects.model.src.components.attention.registry import ATTENTION_REGISTRY
from projects.model.src.components.mlp.registry import MLP_REGISTRY
from projects.model.src.components.normalization.registry import NORMALIZATION_REGISTRY

"""
Заметка:
    Один блок трансформера
"""

class TransformerBlock(nn.Module):
    def __init__(
        self,
        attention: nn.Module,
        norm1: nn.Module,
        mlp: nn.Module,
        norm2: nn.Module,
        norm_position: str = "pre",
    ):
        super().__init__()
        if norm_position not in ("pre", "post"):
            raise ValueError(f"Unknown norm_position: {norm_position}")
        self.attention = attention
        self.norm1 = norm1
        self.mlp = mlp
        self.norm2 = norm2
        self.norm_position = norm_position

    def forward(self, x: torch.Tensor, block_mask: BlockMask | None = None) -> torch.Tensor:
        if self.norm_position == "pre":
            x = x + self.attention(self.norm1(x), block_mask=block_mask)
            x = x + self.mlp(self.norm2(x))
        else:
            x = self.norm1(x + self.attention(x, block_mask=block_mask))
            x = self.norm2(x + self.mlp(x))
        return x