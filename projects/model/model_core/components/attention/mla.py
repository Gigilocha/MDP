import torch
import torch.nn as nn
import torch.nn.functional as F
from ..primitives.rope import RoPE
from .registry import register_attention


@register_attention("mla")
class MultiHeadLatentAttention(nn.Module):
    """
    Multi-Head Latent Attention (DeepSeek-V2/V3).

    Идея:
        Вместо полноранговых K, V для каждой головы — сжимаем вход
        в низкоранговый латентный вектор c_kv (dim = d_latent),
        а затем "абсорбируем" up-проекции в Q при decoding.

    Два компонента:
        1. Latent-часть (NoPE): c_kv = x @ W_dkv  (dim = d_latent)
           Внимание считается напрямую в латентном пространстве:
           q_absorbed = q @ W_uk  (up-проекция K сворачивается в Q)
           score = q_absorbed @ c_kv^T
        2. RoPE-часть (decoupled): k_rope = RoPE(x @ W_kr)  (dim = d_rope)
           Хранится отдельно, не сжимается, чтобы сохранить точную
           позиционную семантику.

    KV cache на токен: d_latent + d_rope (например, 512 + 64 = 576),
    что на ~93% меньше, чем у 128-голового MHA [citation:3][citation:15].

    Внимание:
        score = (q_nope @ c_kv^T) + (q_rope @ k_rope^T)
        out   = softmax(score) @ (c_kv @ W_uv)
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        d_latent: int = 512,    # размер сжатого латента для K/V
        d_rope: int = 64,       # размер decoupled RoPE-ключа
        rope: nn.Module | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.d_latent = d_latent
        self.d_rope = d_rope

        # --- Down-проекции ---
        # Q сжимается в латентное пространство (NoPE-часть)
        self.q_down = nn.Linear(hidden_size, d_latent, bias=False)
        # K/V сжимаются в общий латентный вектор
        self.kv_down = nn.Linear(hidden_size, d_latent, bias=False)

        # --- Up-проекции (для inference "абсорбируются" в Q) ---
        # W_uk: латент -> K для каждой головы
        self.k_up = nn.Linear(d_latent, num_heads * head_dim, bias=False)
        # W_uv: латент -> V для каждой головы
        self.v_up = nn.Linear(d_latent, num_heads * head_dim, bias=False)

        # --- Decoupled RoPE ---
        # Отдельная проекция для позиционного ключа (не сжимается)
        self.k_rope_proj = nn.Linear(hidden_size, num_heads * d_rope, bias=False)
        # Q для RoPE-части (тоже отдельно)
        self.q_rope_proj = nn.Linear(hidden_size, num_heads * d_rope, bias=False)

        # --- Выход ---
        self.output_layer = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        self.rope = rope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H = self.num_heads
        d = self.head_dim

        # ========== 1. Latent-часть (NoPE) ==========
        # Сжимаем вход в латентное пространство
        c_q = self.q_down(x)      # (B, T, d_latent)
        c_kv = self.kv_down(x)    # (B, T, d_latent) — это и есть KV cache!

        # Q в латентном пространстве: (B, T, d_latent) -> (B, H, T, d_latent)?
        # Нет: Q не разбивается на головы в латентном пространстве.
        # Вместо этого "абсорбируем" W_uk в Q:
        # q_absorbed[h] = c_q @ W_uk[h]  (для каждой головы)
        # Но W_uk имеет форму (d_latent, H*d).
        # Эквивалентно: c_q @ W_uk -> (B, T, H*d) -> view (B, H, T, d)
        # Однако при inference мы можем предвычислить W_uk @ c_kv^T,
        # чтобы не декомпрессировать K. Здесь для ясности делаем
        # "наивную" версию с up-проекцией.

        # Абсорбированный Q: (B, T, d_latent) @ (d_latent, H*d)
        # -> (B, T, H*d) -> (B, H, T, d)
        q_absorbed = self.k_up(c_q)  # используем W_uk как "up-проекцию Q"
        q_absorbed = q_absorbed.view(B, T, H, d).transpose(1, 2)

        # K в латентном пространстве: c_kv (B, T, d_latent)
        # Для attention score: q_absorbed (B, H, T, d) @ c_kv^T?
        # Размерности не совпадают: d vs d_latent.
        # Правильно: score_nope = c_q @ W_uk @ c_kv^T
        # = (c_q @ W_uk) @ c_kv^T, где (c_q @ W_uk) имеет dim d_latent?
        #
        # В оригинале MLA:
        #   q_nope = c_q @ W_uq  (dim = H*d)
        #   score_nope = q_nope @ c_kv^T  (через W_uk, абсорбированный)
        #
        # Для простоты и корректности размерностей:
        #   q_nope = c_q @ W_uq  -> (B, H, T, d)
        #   k_nope = c_kv @ W_uk -> (B, H, T, d)  (но это декомпрессия!)
        #
        # В "абсорбированном" варианте:
        #   score_nope = (c_q @ W_uq) @ (c_kv @ W_uk)^T
        #              = c_q @ (W_uq @ W_uk^T) @ c_kv^T
        #   Матрица (W_uq @ W_uk^T) имеет размер (d_latent, d_latent).
        #   Её можно предвычислить.
        #
        # Здесь реализуем через явную up-проекцию для наглядности:
        q_nope = self.k_up(c_q).view(B, T, H, d).transpose(1, 2)
        # K_nope: c_kv -> up-проекция (в реальном inference НЕ делается)
        k_nope = self.k_up(c_kv).view(B, T, H, d).transpose(1, 2)

        # ========== 2. RoPE-часть (decoupled) ==========
        # Q_rope и K_rope — отдельные, не сжимаются
        q_rope = self.q_rope_proj(x).view(B, T, H, self.d_rope).transpose(1, 2)
        k_rope = self.k_rope_proj(x).view(B, T, H, self.d_rope).transpose(1, 2)

        if self.rope is not None:
            q_rope = self.rope(q_rope)
            k_rope = self.rope(k_rope)

        # ========== 3. Внимание ==========
        # score = q_nope @ k_nope^T + q_rope @ k_rope^T
        # В "наивной" версии (с декомпрессией) можно просто сложить
        # q_nope и q_rope по последней оси? Нет, они разной размерности.
        # Считаем два score и складываем.
        scale = (d + self.d_rope) ** -0.5
        score_nope = torch.matmul(q_nope, k_nope.transpose(-2, -1)) * scale
        score_rope = torch.matmul(q_rope, k_rope.transpose(-2, -1)) * scale
        score = score_nope + score_rope

        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        score = score.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(score, dim=-1)

        # V: up-проекция из c_kv (в реальном inference тоже абсорбируется)
        v = self.v_up(c_kv).view(B, T, H, d).transpose(1, 2)  # (B, H, T, d)

        attn_output = torch.matmul(attn_weights, v)  # (B, H, T, d)

        # ========== 4. Склейка и выход ==========
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, H * d)
        return self.output_layer(attn_output)