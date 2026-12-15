import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import BlockMask

from model.components.attention.registry import ATTENTION_REGISTRY
from model.components.mlp.registry import MLP_REGISTRY
from model.components.normalization.registry import NORMALIZATION_REGISTRY


"""
Заметка:
    
"""


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_heads: int,
        num_kv_heads: int,
        use_qk_norm: bool,
        qk_norm_eps: float,
        rope_theta: float,
        max_position_embeddings: int,
        intermediate_size: int,
        norm_eps: float,
        attention_type: str = "gqa",
        mlp_type: str = "swiglu",
        norm_type: str = "rmsnorm",
    ):
        super().__init__()
        norm_cls = NORMALIZATION_REGISTRY[norm_type]
        attn_cls = ATTENTION_REGISTRY[attention_type]
        mlp_cls = MLP_REGISTRY[mlp_type]

        self.norm1 = norm_cls(hidden_size, eps=norm_eps)
        self.attention = attn_cls(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            use_qk_norm=use_qk_norm,
            qk_norm_eps=qk_norm_eps,
            rope_theta=rope_theta,
            max_position_embeddings=max_position_embeddings,
        )
        self.norm2 = norm_cls(hidden_size, eps=norm_eps)
        self.mlp = mlp_cls(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, block_mask: BlockMask | None = None) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), block_mask=block_mask)
        x = x + self.mlp(self.norm2(x))
        return x