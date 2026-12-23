import torch
import torch.nn as nn
from .registry import register_primitive

"""
Заметка:

Этот модуль реализует Rotary Position Embeddings (RoPE) для трансформеров.
RoPE кодирует позиционную информацию через поворот векторов в подпространствах,
что позволяет модели учитывать порядок токенов без явного добавления эмбеддингов позиций.

Ключевые моменты:
- theta_i: вычисляет базовые частоты для каждой пары измерений (по чётным индексам).
- rope_matrix: строит матрицу углов поворота для всех позиций последовательности.
- cos_sin: предвычисляет косинусы и синусы углов — это ускоряет применение RoPE.
- apply_rope: применяет поворот к входному тензору x по формуле вращения в 2D-подпространствах.

Параметры:
- head_dim: размерность головы внимания (должно быть чётным).
- rope_theta: базовый параметр масштаба частот (например, 10000 или 100000).
- seq_len: длина последовательности токенов.

Особенности реализации:
- Вычисления выполняются в float для стабильности.
- Поворот применяется независимо к каждой паре соседних измерений (dim 2i, 2i+1).
- Ожидается, что x имеет форму [batch, num_heads, seq_len, head_dim].

Типичные проблемы и проверки:
- Если head_dim нечётный, деление пополам приведёт к потере одного измерения — лучше явно проверять чётность.
- Для длинных последовательностей и больших head_dim стоит убедиться, что память не становится узким местом.
- Значения rope_theta влияют на диапазон кодируемых дистанций между токенами.
"""

def theta_i(head_dim: int, rope_theta: float) -> torch.Tensor:
    i = torch.arange(0, head_dim, 2).float()
    return rope_theta ** (-i / head_dim)


def rope_matrix(seq_len: int, theta_i: torch.Tensor) -> torch.Tensor:
    m = torch.arange(seq_len).float()
    return torch.outer(m, theta_i)


def cos_sin(rotation_angle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return rotation_angle.cos(), rotation_angle.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    rotated_x1 = x1 * cos - x2 * sin
    rotated_x2 = x1 * sin + x2 * cos
    return torch.cat([rotated_x1, rotated_x2], dim=-1)


@register_primitive("rope")
class RoPE(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float, max_position_embeddings: int):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        self.head_dim = head_dim
        thetas = theta_i(head_dim, rope_theta)
        angles = rope_matrix(max_position_embeddings, thetas)
        cos, sin = cos_sin(angles)
        # persistent=False: буферы не попадают в state_dict и не дублируются в чекпоинте
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[-2]
        return apply_rope(x, self.cos[:seq_len], self.sin[:seq_len])