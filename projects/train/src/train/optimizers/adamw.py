from torch.optim import AdamW
from .registry import register_optimizer


"""
Заметка:
    
"""


@register_optimizer("adamw")
class CustomAdamW(AdamW):
    pass