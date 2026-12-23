import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import create_block_mask, BlockMask
from .block import TransformerBlock
from projects.model.src.components.library import (
    build_attention,
    build_embedding,
    build_mlp,
    build_normalization,
    build_position_encoding,
)
from projects.model.src.model_config import ModelConfig

# Компиляция flex_attention
_create_block_mask = torch.compile(create_block_mask)

"""
Заметка:
    Архитектура: Transformer (dense_type_1)
"""

class DenseType1(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.num_heads = cfg.attention.num_heads

        hidden_size = cfg.model.hidden_size
        head_dim = cfg.attention.head_dim
        max_length = cfg.sequence.max_length

        # Эмбеддинги
        self.embedding = build_embedding(cfg.embeddings.token)

        # Позиционное кодирование — одно на модель, шарится между слоями
        self.rope = build_position_encoding(cfg.position_encoding, head_dim, max_length)

        # Блоки
        self.transformer_blocks = nn.ModuleList()
        for _ in range(cfg.model.num_layers):
            attn = build_attention(cfg.attention, hidden_size, self.rope)
            norm1 = build_normalization(cfg.normalizations.attention, hidden_size)
            norm2 = build_normalization(cfg.normalizations.mlp, hidden_size)
            mlp = build_mlp(cfg.mlp, hidden_size)
            self.transformer_blocks.append(
                TransformerBlock(
                    attention=attn,
                    norm1=norm1,
                    mlp=mlp,
                    norm2=norm2,
                    norm_position=cfg.block.norm_position,
                )
            )

        self.final_norm = build_normalization(cfg.normalizations.final, hidden_size)

        vocab_size = cfg.embeddings.token.vocab_size
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if cfg.output.tie_embeddings:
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