import torch.nn as nn
from .registry import register_embedding


@register_embedding("learned")
class LearnedTokenEmbedding(nn.Embedding):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__(vocab_size, embedding_dim)