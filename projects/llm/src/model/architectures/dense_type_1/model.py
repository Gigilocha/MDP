import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import create_block_mask, BlockMask
from .block import TransformerBlock
from model.components.normalization.registry import NORMALIZATION_REGISTRY
from model.components.primitives.registry import PRIMITIVE_REGISTRY

_create_block_mask = torch.compile(create_block_mask)


"""
Заметка:
    
"""


class DenseType1(nn.Module):
    """Архитектура: Transformer (dense_type_1)."""
    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        hidden_size: int,
        head_dim: int,
        num_heads: int,
        num_kv_heads: int,
        use_qk_norm: bool,
        qk_norm_eps: float,
        rope_theta: float,
        max_position_embeddings: int,
        intermediate_size: int,
        norm_eps: float,
        tie_word_embeddings: bool = True,
        attention_type: str = "gqa",
        mlp_type: str = "swiglu",
        norm_type: str = "rmsnorm",
    ):
        super().__init__()
        self.num_heads = num_heads

        # Embedding (можно тоже из primitive registry)
        self.embedding = nn.Embedding(vocab_size, hidden_size)

        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                hidden_size=hidden_size,
                head_dim=head_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                use_qk_norm=use_qk_norm,
                qk_norm_eps=qk_norm_eps,
                rope_theta=rope_theta,
                max_position_embeddings=max_position_embeddings,
                intermediate_size=intermediate_size,
                norm_eps=norm_eps,
                attention_type=attention_type,
                mlp_type=mlp_type,
                norm_type=norm_type,
            )
            for _ in range(num_layers)
        ])

        norm_cls = NORMALIZATION_REGISTRY[norm_type]
        self.final_norm = norm_cls(hidden_size, eps=norm_eps)

        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids, document_ids=None, attention_mask=None):
        B, T = input_ids.shape
        block_mask = None

        if document_ids is not None:
            def mask_mod(b, h, q_idx, kv_idx):
                is_causal = q_idx >= kv_idx
                is_same_doc = document_ids[b, q_idx] == document_ids[b, kv_idx]
                return is_causal & is_same_doc
            block_mask = _create_block_mask(mask_mod, B, self.num_heads, T, T, device=input_ids.device)
        elif attention_mask is not None:
            def mask_mod(b, h, q_idx, kv_idx):
                is_causal = q_idx >= kv_idx
                is_valid_q = attention_mask[b, q_idx] == 1
                is_valid_kv = attention_mask[b, kv_idx] == 1
                return is_causal & is_valid_q & is_valid_kv
            block_mask = _create_block_mask(mask_mod, B, self.num_heads, T, T, device=input_ids.device)

        x = self.embedding(input_ids)
        for block in self.transformer_blocks:
            x = block(x, block_mask=block_mask)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits