EMBEDDING_REGISTRY: dict[str, type] = {}


def register_embedding(name: str):
    def decorator(cls):
        EMBEDDING_REGISTRY[name] = cls
        return cls
    return decorator