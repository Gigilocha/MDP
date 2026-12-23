from model_core.components.library import (
    ATTENTION_REGISTRY,
    MLP_REGISTRY,
    NORMALIZATION_REGISTRY,
    PRIMITIVE_REGISTRY,
    EMBEDDING_REGISTRY,
)


def test_attention_registered():
    assert "gqa" in ATTENTION_REGISTRY


def test_mlp_registered():
    assert "swiglu" in MLP_REGISTRY


def test_normalization_registered():
    assert "rmsnorm" in NORMALIZATION_REGISTRY
    assert "layernorm" in NORMALIZATION_REGISTRY


def test_primitive_registered():
    assert "rope" in PRIMITIVE_REGISTRY


def test_embedding_registered():
    assert "learned" in EMBEDDING_REGISTRY