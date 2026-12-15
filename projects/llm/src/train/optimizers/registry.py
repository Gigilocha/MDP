OPTIMIZER_REGISTRY: dict[str, type] = {}

def register_optimizer(name: str):
    def decorator(cls):
        OPTIMIZER_REGISTRY[name] = cls
        return cls
    return decorator