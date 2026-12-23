"""
Заметка: 

"""

PRIMITIVE_REGISTRY: dict[str, type] = {}

def register_primitive(name: str):
    def decorator(cls):
        PRIMITIVE_REGISTRY[name] = cls
        return cls
    return decorator