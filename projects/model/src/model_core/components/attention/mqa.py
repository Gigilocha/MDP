import torch
import torch.nn as nn
import torch.nn.functional as F
from ..primitives.rope import RoPE
from .registry import register_attention


@register_attention("mqa")
class MultiQueryAttention(nn.Module):
    """
    Multi-Query Attention (Shazeer 2019).

    Крайний случай GQA: num_kv_heads == 1.
    Все Q-головы делят одну пару K и V.

    Экономия:
        K/V проекции: hidden_size * head_dim (в num_heads раз меньше).
        KV cache на токен: 2 * head_dim (в num_heads раз меньше, чем MHA).

    Компромисс: выразительность ниже, чем у MHA/GQA, но inference быстрее.
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_heads: int,
        q_norm: nn.Module | None = None,
        k_norm: nn.Module | None = None,
        rope: nn.Module | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads

        # Q — широкая
        self.q_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        # K, V — одна голова
        self.k_layer = nn.Linear(hidden_size, head_dim, bias=False)
        self.v_layer = nn.Linear(hidden_size, head_dim, bias=False)
        self.output_layer = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        self.q_norm = q_norm if q_norm is not None else nn.Identity()
        self.k_norm = k_norm if k_norm is not None else nn.Identity()
        self.rope = rope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # --- 1. Проекции ---
        # Q: (B, H, T, d)
        q = self.q_layer(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # K, V: (B, 1, T, d) — одна голова
        k = self.k_layer(x).view(B, T, 1, self.head_dim).transpose(1, 2)
        v = self.v_layer(x).view(B, T, 1, self.head_dim).transpose(1, 2)

        # --- 2. QK-Norm ---
        q = self.q_norm(q)
        k = self.k_norm(k)

        # --- 3. RoPE ---
        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        # --- 4. Расширение K/V до числа Q-голов ---
        # repeats = num_heads / 1 = num_heads
        # Каждая Q-голова получает одну и ту же K/V-голову
        k = k.expand(-1, self.num_heads, -1, -1)  # (B, H, T, d) — view, без копии
        v = v.expand(-1, self.num_heads, -1, -1)

        # --- 5. Внимание ---
        attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # --- 6. Склейка и выход ---
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        return self.output_layer(attn_output)