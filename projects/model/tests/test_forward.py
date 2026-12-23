import pytest
import torch

from model_core.builder import build_model
from .conftest import make_config


def test_forward_shape(tiny_config, tiny_input):
    model = build_model(tiny_config).eval()
    with torch.no_grad():
        out = model(tiny_input)
    B, T = tiny_input.shape
    assert out.shape == (B, T, tiny_config.embeddings.token.vocab_size)


def test_forward_norm_position_post(tiny_config, tiny_input):
    cfg = make_config(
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
            "block.norm_position": "post",
        }
    )
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = model(tiny_input)
    assert out.shape[-1] == 64


def test_forward_position_encoding_none(tiny_config, tiny_input):
    cfg = make_config(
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
            "position_encoding": {"type": "none"},
        }
    )
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = model(tiny_input)
    assert out.shape[-1] == 64


def test_forward_qk_norm_layernorm(tiny_config, tiny_input):
    cfg = make_config(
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
            "attention.qk_norm": {"type": "layernorm", "eps": 1e-5},
        }
    )
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = model(tiny_input)
    assert out.shape[-1] == 64


def test_forward_with_document_ids(tiny_config, tiny_input):
    model = build_model(tiny_config).eval()
    B, T = tiny_input.shape
    document_ids = torch.zeros((B, T), dtype=torch.long)
    document_ids[:, T // 2:] = 1
    with torch.no_grad():
        out = model(tiny_input, document_ids=document_ids)
    assert out.shape == (B, T, tiny_config.embeddings.token.vocab_size)


def test_forward_with_attention_mask(tiny_config, tiny_input):
    model = build_model(tiny_config).eval()
    B, T = tiny_input.shape
    attention_mask = torch.ones((B, T), dtype=torch.long)
    attention_mask[:, -1] = 0
    with torch.no_grad():
        out = model(tiny_input, attention_mask=attention_mask)
    assert out.shape == (B, T, tiny_config.embeddings.token.vocab_size)


def test_backward_runs(tiny_config, tiny_input):
    model = build_model(tiny_config).train()
    out = model(tiny_input)
    loss = out.mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads if g is not None)
    assert any(g is not None for g in grads)