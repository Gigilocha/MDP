import pytest
from pydantic import ValidationError

from model_core.model_config import ModelConfig
from .conftest import make_config, BASE_CONFIG


def test_base_config_valid(base_config):
    assert base_config.model.architecture == "dense_type_1"
    assert base_config.attention.type == "gqa"


def test_extra_field_forbidden():
    raw = dict(BASE_CONFIG)
    raw["unknown_section"] = {}
    with pytest.raises(ValidationError):
        ModelConfig.model_validate(raw)


def test_extra_field_inside_component_forbidden():
    raw = make_config().model_dump()
    raw["attention"]["unknown_field"] = 1
    with pytest.raises(ValidationError):
        ModelConfig.model_validate(raw)


def test_num_heads_divisible_by_num_kv_heads():
    raw = make_config().model_dump()
    raw["attention"]["num_kv_heads"] = 3  # 4 % 3 != 0
    with pytest.raises(ValidationError, match="divisible"):
        ModelConfig.model_validate(raw)


def test_embedding_dim_must_equal_hidden_size():
    raw = make_config().model_dump()
    raw["embeddings"]["token"]["embedding_dim"] = 32  # hidden_size=64
    with pytest.raises(ValidationError, match="embedding_dim"):
        ModelConfig.model_validate(raw)


def test_rope_requires_even_head_dim():
    raw = make_config().model_dump()
    raw["attention"]["head_dim"] = 15
    with pytest.raises(ValidationError, match="even"):
        ModelConfig.model_validate(raw)


def test_rope_not_required_when_position_encoding_none():
    raw = make_config().model_dump()
    raw["attention"]["head_dim"] = 15
    raw["position_encoding"] = None
    cfg = ModelConfig.model_validate(raw)
    assert cfg.position_encoding is None


def test_position_encoding_none_type():
    cfg = make_config(**{"position_encoding": {"type": "none"}})
    assert cfg.position_encoding.type == "none"


def test_qk_norm_none():
    cfg = make_config(**{"attention.qk_norm": None})
    assert cfg.attention.qk_norm is None


def test_qk_norm_layernorm():
    cfg = make_config(
        **{"attention.qk_norm": {"type": "layernorm", "eps": 1e-5}}
    )
    assert cfg.attention.qk_norm.type == "layernorm"


def test_norm_position_post():
    cfg = make_config(**{"block.norm_position": "post"})
    assert cfg.block.norm_position == "post"


def test_invalid_norm_position():
    with pytest.raises(ValidationError):
        make_config(**{"block.norm_position": "middle"})


def test_tie_embeddings_true_requires_dims_equal():
    # уже проверено выше через embedding_dim != hidden_size,
    # здесь — что при tie_embeddings=False не падает
    cfg = make_config(**{"output.tie_embeddings": False})
    assert cfg.output.tie_embeddings is False