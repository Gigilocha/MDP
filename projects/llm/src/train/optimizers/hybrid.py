from .registry import register_optimizer
from .muon import Muon
from torch.optim import AdamW
import torch.nn as nn
import torch


"""
Заметка:
    
"""


def split_params(model: nn.Module):
    muon_params, adamw_params = [], []
    for name, param in model.named_parameters():
        if param.ndim >= 2 and "embedding" not in name and "lm_head" not in name:
            muon_params.append(param)
        else:
            adamw_params.append(param)
    return muon_params, adamw_params


class CombinedOptimizer:
    def __init__(self, optimizers):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        groups = []
        for opt in self.optimizers:
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None) -> None:
        for opt in self.optimizers:
            opt.step()

    def state_dict(self) -> dict:
        return {f"optimizer_{i}": opt.state_dict() for i, opt in enumerate(self.optimizers)}

    def load_state_dict(self, state_dict: dict) -> None:
        for i, opt in enumerate(self.optimizers):
            opt.load_state_dict(state_dict[f"optimizer_{i}"])

@register_optimizer("muon_adamw")
class HybridOptimizer:
    """Гибрид: Muon для 2D, AdamW для остального."""
    def __init__(
        self,
        model: nn.Module,
        adamw_lr: float,
        adamw_weight_decay: float,
        muon_lr: float = 0.02,
        muon_weight_decay: float = 0.0,
        muon_momentum: float = 0.95,
    ):
        muon_params, adamw_params = split_params(model)
        self.muon_opt = Muon(muon_params, lr=muon_lr, momentum=muon_momentum, weight_decay=muon_weight_decay)
        self.adamw_opt = AdamW(adamw_params, lr=adamw_lr, weight_decay=adamw_weight_decay, fused=torch.cuda.is_available())

        for group in self.muon_opt.param_groups:
            group["base_lr"] = muon_lr
        for group in self.adamw_opt.param_groups:
            group["base_lr"] = adamw_lr

        self.optimizers = [self.muon_opt, self.adamw_opt]

    @property
    def param_groups(self):
        groups = []
        for opt in self.optimizers:
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        for opt in self.optimizers:
            opt.step()

    def state_dict(self):
        return {f"optimizer_{i}": opt.state_dict() for i, opt in enumerate(self.optimizers)}

    def load_state_dict(self, state_dict):
        for i, opt in enumerate(self.optimizers):
            opt.load_state_dict(state_dict[f"optimizer_{i}"])