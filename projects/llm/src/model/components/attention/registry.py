"""
Заметка:
    Здесь происходит регистрация видов механизма внимания.
"""


# Регулярка для вида 
ATTENTION_REGISTRY: dict[str, type] = {}

# Функция регистрации
def register_attention(name: str):
    def decorator(cls):
        ATTENTION_REGISTRY[name] = cls
        return cls
    return decorator