from .dense.type_1.model import DenseType1

ARCHITECTURE_REGISTRY: dict[str, type] = {
    "dense_type_1": DenseType1,
}


def register_architecture(name: str):
    def decorator(cls):
        ARCHITECTURE_REGISTRY[name] = cls
        return cls
    return decorator