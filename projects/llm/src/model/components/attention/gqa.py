import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, BlockMask
from ..primitives.rope import RoPE
from .registry import register_attention

# Компиляция flex_attention для block-diagonal внимания
_flex_attention = torch.compile(flex_attention)


"""
Заметка:
    Механизм внимания GQA
"""


# Класс механизма внимания GQA
@register_attention("gqa")
class GroupedQueryAttention(nn.Module):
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
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads

        self.q_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_layer = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_layer = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.output_layer = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        self.q_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps) if use_qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps) if use_qk_norm else nn.Identity()

        self.rope = RoPE(head_dim, rope_theta, max_position_embeddings)

    def forward(self, x: torch.Tensor, block_mask: BlockMask | None = None) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_layer(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_layer(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_layer(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = self.rope(q, T)
        k = self.rope(k, T)

        repeats = self.num_heads // self.num_kv_heads
        k = torch.repeat_interleave(k, repeats, dim=1)
        v = torch.repeat_interleave(v, repeats, dim=1)

        if block_mask is not None:
            attn_output = _flex_attention(q, k, v, block_mask=block_mask)
        else:
            attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        return self.output_layer(attn_output)