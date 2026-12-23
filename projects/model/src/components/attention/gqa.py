import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, BlockMask
from ..primitives.rope import RoPE
from .registry import register_attention

# Компилируем flex_attention в граф — ускоряет выполнение. flex_attention позволяет задавать маску через функцию/BlockMask, а не только стандартную causal-маску.
_flex_attention = torch.compile(flex_attention)


@register_attention("gqa")  # регистрируем класс под именем "gqa"
class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA).

    Идея:
        - MHA: num_kv_heads == num_heads  (у каждой Q-головы свои K/V)
        - MQA: num_kv_heads == 1          (все Q-головы делят одну пару K/V)
        - GQA: num_kv_heads — промежуточное значение.
        Несколько Q-голов делят одну пару K/V.

    Экономия: K/V проекции уже в (num_heads / num_kv_heads) раз,
    и внимание считается над меньшим числом K/V-голов (до repeat).
    """
    def __init__(
        self,
        hidden_size: int,                   # C — размер эмбеддинга
        head_dim: int,                      # d — размер одной головы
        num_heads: int,                     # H — число Q-голов
        num_kv_heads: int,                  # KV — число K/V-голов (KV <= H, H % KV == 0)
        q_norm: nn.Module | None = None,    # QK-Norm для Q (опционально)
        k_norm: nn.Module | None = None,    # QK-Norm для K (опционально)
        rope: nn.Module | None = None,      # RoPE (опционально)
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads

        # --- Проекции ---
        # Q: широкая — H * d
        self.q_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        # K, V: узкие — KV * d. Именно здесь основная экономия GQA.
        self.k_layer = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_layer = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        # Выходная проекция: обратно в hidden_size
        self.output_layer = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        # --- Нормализации ---
        # QK-Norm стабилизирует обучение (нормализуем Q и K перед вниманием).
        # Если не передали — Identity (no-op).
        self.q_norm = q_norm if q_norm is not None else nn.Identity()
        self.k_norm = k_norm if k_norm is not None else nn.Identity()

        # RoPE применяется к Q и K (позиционная информация), не к V.
        self.rope = rope

    def forward(self, x: torch.Tensor, block_mask: BlockMask | None = None) -> torch.Tensor:
        # x: (B, T, C)
        B, T, C = x.shape

        # --- 1. Проекции + разбиение на головы ---
        # view(B, T, n_heads, head_dim) — разбиваем вектор на головы
        # transpose(1, 2) — получаем (B, n_heads, T, head_dim)
        #   именно этот формат ожидают SDPA и flex_attention
        q = self.q_layer(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_layer(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_layer(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # --- 2. Нормализация (до RoPE — стандартная практика) ---
        # Нормируем до repeat_interleave: эффективнее (меньше тензоров).
        q = self.q_norm(q)
        k = self.k_norm(k)

        # --- 3. RoPE (только Q и K) ---
        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        # --- 4. Расширение K/V под число Q-голов ---
        # repeats = H / KV — сколько Q-голов делят одну пару K/V.
        # repeat_interleave (а не repeat) — копии идут подряд:
        #   K[0] -> Q[0..repeats-1], K[1] -> Q[repeats..2*repeats-1], ...
        # Это «групповое» соответствие, а не чередующееся.
        repeats = self.num_heads // self.num_kv_heads
        k = torch.repeat_interleave(k, repeats, dim=1)
        v = torch.repeat_interleave(v, repeats, dim=1)

        # --- 5. Внимание ---
        # Если передана блочная маска (document-mask, sliding window и т.п.)
        # — используем flex_attention с ней.
        # Иначе — стандартное SDPA с causal-маской.
        # Обе функции возвращают (B, n_heads, T, head_dim).
        if block_mask is not None:
            attn_output = _flex_attention(q, k, v, block_mask=block_mask)
        else:
            attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # --- 6. Склейка голов и выход ---
        # transpose(1, 2) -> (B, T, n_heads, head_dim)
        # contiguous() обязателен перед view после transpose
        # view(B, T, C) — склеиваем головы обратно (H * d == C)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)

        # Финальная линейная проекция в hidden_size
        return self.output_layer(attn_output)