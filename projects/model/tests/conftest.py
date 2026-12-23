import copy
import pytest
import torch

from model_core.model_config import ModelConfig


BASE_CONFIG = {
    "model": {
        "architecture": "dense_type_1",
        "hidden_size": 64,
        "num_layers": 2,
    },
    "sequence": {"max_length": 64},
    "embeddings": {
        "token": {
            "type": "learned",
            "vocab_size": 128,
            "embedding_dim": 64,
        }
    },
    "position_encoding": {"type": "rope", "theta": 10000.0},
    "block": {"norm_position": "pre", "residual": "standard"},
    "attention": {
        "type": "gqa",
        "num_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 16,
        "qk_norm": {"type": "rmsnorm", "eps": 1e-6},
    },
    "mlp": {"type": "swiglu", "intermediate_size": 128},
    "normalizations": {
        "attention": {"type": "rmsnorm", "eps": 1e-6},
        "mlp": {"type": "rmsnorm", "eps": 1e-6},
        "final": {"type": "rmsnorm", "eps": 1e-6},
    },
    "output": {"type": "lm_head", "tie_embeddings": True},
}


def make_config(**overrides) -> ModelConfig:
    raw = copy.deepcopy(BASE_CONFIG)
    for path, value in overrides.items():
        keys = path.split(".")
        d = raw
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = value
    return ModelConfig.model_validate(raw)


@pytest.fixture
def base_config() -> ModelConfig:
    return make_config()


@pytest.fixture
def tiny_config() -> ModelConfig:
    """Совсем маленькая модель для быстрых forward-тестов."""
    return make_config(
        **{
            "model.hidden_size": 32,
            "model.num_layers": 1,
            "embeddings.token.embedding_dim": 32,
            "embeddings.token.vocab_size": 64,
            "attention.num_heads": 2,
            "attention.num_kv_heads": 1,
            "attention.head_dim": 16,
            "mlp.intermediate_size": 64,
            "sequence.max_length": 32,
        }
    )


@pytest.fixture
def tiny_input(tiny_config):
    torch.manual_seed(0)
    B, T = 2, 8
    return torch.randint(0, tiny_config.embeddings.token.vocab_size, (B, T))