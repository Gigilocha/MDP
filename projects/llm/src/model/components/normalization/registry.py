"""
Заметка:
    Регистрации нормализации
"""


NORMALIZATION_REGISTRY: dict[str, type] = {}

def register_normalization(name: str):
    def decorator(cls):
        NORMALIZATION_REGISTRY[name] = cls
        return cls
    return decorator