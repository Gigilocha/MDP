from pydantic import BaseModel


# Конфиг токенизизатора
class TokenizerConfig(BaseModel):
    vocab_size: int
    sample_chars: int
    special_tokens: dict
    split_pattern: str