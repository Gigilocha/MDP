import model.components.library
from .dense_type_1.model import DenseType1


"""
Заметка:
    
"""


ARCHITECTURE_REGISTRY = {
    "dense_type_1": DenseType1,
}

def register_architecture(name: str):
    def decorator(cls):
        ARCHITECTURE_REGISTRY[name] = cls
        return cls
    return decorator