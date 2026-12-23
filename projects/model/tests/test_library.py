import torch.nn as nn

from model_core.components.library import (
    build_attention,
    build_embedding,
    build_mlp,
    build_normalization,
    build_position_encoding,
)
from .conftest import make_config


def test_build_normalization_rmsnorm(base_config):
    norm = build_normalization(base_config.normalizations.attention, 64)
    assert isinstance(norm, nn.Module)
    assert hasattr(norm, "weight")
    assert not hasattr(norm, "bias")


def test_build_normalization_layernorm():
    cfg = make_config(**{"normalizations.attention": {"type": "layernorm", "eps": 1e-5}})
    norm = build_normalization(cfg.normalizations.attention, 64)
    assert hasattr(norm, "weight") and hasattr(norm, "bias")


def test_build_normalization_none_is_identity():
    assert isinstance(build_normalization(None, 64), nn.Identity)


def test_build_position_encoding_rope(base_config):
    rope = build_position_encoding(base_config.position_encoding, 16, 64)
    assert rope is not None
    assert rope.head_dim == 16


def test_build_position_encoding_none(base_config):
    assert build_position_encoding(None, 16, 64) is None


def test_build_position_encoding_none_type():
    cfg = make_config(**{"position_encoding": {"type": "none"}})
    assert build_position_encoding(cfg.position_encoding, 16, 64) is None


def test_build_attention_with_qk_norm_and_rope(base_config):
    rope = build_position_encoding(base_config.position_encoding, 16, 64)
    attn = build_attention(base_config.attention, 64, rope)
    # q_norm и k_norm — независимые экземпляры
    assert attn.q_norm is not attn.k_norm
    assert not isinstance(attn.q_norm, nn.Identity)
    assert attn.rope is rope


def test_build_attention_without_qk_norm():
    cfg = make_config(**{"attention.qk_norm": None})
    attn = build_attention(cfg.attention, 64, None)
    assert isinstance(attn.q_norm, nn.Identity)
    assert isinstance(attn.k_norm, nn.Identity)
    assert attn.rope is None


def test_build_mlp(base_config):
    mlp = build_mlp(base_config.mlp, 64)
    assert isinstance(mlp, nn.Module)


def test_build_embedding(base_config):
    emb = build_embedding(base_config.embeddings.token)
    assert isinstance(emb, nn.Embedding)
    assert emb.num_embeddings == 128
    assert emb.embedding_dim == 64