from .registry import OPTIMIZER_REGISTRY

# Импортируем все оптимизаторы, чтобы они зарегистрировались
from . import muon
from . import adamw
from . import hybrid


"""
Заметка:
    Создает оптимизатор по типу из конфига.
        
    config.training.optimizer.type — ключ в OPTIMIZER_REGISTRY
    config.training.optimizer.params — параметры для конструктора
"""


def build_optimizer(config, model):
    opt_cfg = config.training.optimizer
    opt_type = opt_cfg.type
    
    if opt_type not in OPTIMIZER_REGISTRY:
        raise ValueError(f"Неизвестный оптимизатор: {opt_type}. "
                         f"Доступные: {list(OPTIMIZER_REGISTRY.keys())}")
    
    opt_cls = OPTIMIZER_REGISTRY[opt_type]
    return opt_cls(model=model, **opt_cfg.params)