import torch
import torch.nn as nn
import torch.nn.functional as F
from ..primitives.rope import RoPE
from .registry import register_attention


@register_attention("mha")
class MultiHeadAttention(nn.Module):
    """
    Стандартное Multi-Head Attention (Vaswani 2017).

    Ключевое отличие от GQA:
        num_kv_heads == num_heads
        У каждой Q-головы свои K и V. Никакого repeat_interleave не нужно.

    Параметры QKV-проекции: 3 * hidden_size * hidden_size.
    KV cache на токен: 2 * num_heads * head_dim = 2 * hidden_size.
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

        # Q, K, V — все широкие, по num_heads * head_dim
        self.q_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.v_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.output_layer = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        # QK-Norm: нормализуем каждую голову независимо (ширина = head_dim)
        self.q_norm = q_norm if q_norm is not None else nn.Identity()
        self.k_norm = k_norm if k_norm is not None else nn.Identity()

        # RoPE применяется только к Q и K
        self.rope = rope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # --- 1. Проекции + разбиение на головы ---
        # (B, T, H*d) -> (B, H, T, d)
        q = self.q_layer(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_layer(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_layer(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # --- 2. QK-Norm (до RoPE) ---
        q = self.q_norm(q)
        k = self.k_norm(k)

        # --- 3. RoPE ---
        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        # --- 4. Внимание ---
        # MHA: никакого repeat_interleave — головы Q, K, V уже совпадают
        attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # --- 5. Склейка голов и выход ---
        # (B, H, T, d) -> (B, T, H*d) -> (B, T, C)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        return self.output_layer(attn_output)