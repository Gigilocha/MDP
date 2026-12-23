import pytest
import torch.nn as nn

from model_core.builder import build_model, build_model_from_dict
from model_core.architectures.registry import ARCHITECTURE_REGISTRY
from .conftest import BASE_CONFIG


def test_architecture_registered():
    assert "dense_type_1" in ARCHITECTURE_REGISTRY


def test_build_model_from_config(base_config):
    model = build_model(base_config)
    assert isinstance(model, nn.Module)
    assert len(model.transformer_blocks) == base_config.model.num_layers


def test_build_model_from_dict():
    model = build_model_from_dict(BASE_CONFIG)
    assert isinstance(model, nn.Module)


def test_build_model_unknown_architecture():
    raw = dict(BASE_CONFIG)
    raw["model"] = dict(BASE_CONFIG["model"], architecture="unknown")
    with pytest.raises(Exception):
        # pydantic Literal отклонит ещё на валидации
        build_model_from_dict(raw)


def test_rope_shared_between_layers(base_config):
    model = build_model(base_config)
    ropes = [b.attention.rope for b in model.transformer_blocks]
    assert all(r is ropes[0] for r in ropes)


def test_qk_norm_independent_between_layers(base_config):
    model = build_model(base_config)
    q_norms = [b.attention.q_norm for b in model.transformer_blocks]
    assert all(q is not q_norms[0] for q in q_norms[1:])


def test_tie_embeddings_true(base_config):
    model = build_model(base_config)
    assert model.lm_head.weight is model.embedding.weight


def test_tie_embeddings_false():
    raw = {**BASE_CONFIG, "output": {"type": "lm_head", "tie_embeddings": False}}
    model = build_model_from_dict(raw)
    assert model.lm_head.weight is not model.embedding.weight


def test_rope_buffers_not_persistent(base_config):
    model = build_model(base_config)
    rope = model.transformer_blocks[0].attention.rope
    keys = rope.state_dict().keys()
    assert "cos" not in keys
    assert "sin" not in keys