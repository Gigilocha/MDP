"""
Заметка:
    
"""


MLP_REGISTRY: dict[str, type] = {}

def register_mlp(name: str):
    def decorator(cls):
        MLP_REGISTRY[name] = cls
        return cls
    return decorator