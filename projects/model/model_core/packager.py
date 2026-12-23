"""Готовая модель — один файл: конфиг, веса и токенизатор вместе."""
import os
from pathlib import Path

import torch

from model_core.model_config import ModelConfig


def save_model_package(model: torch.nn.Module, cfg: ModelConfig, path: Path, tokenizer=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer_data = None
    if tokenizer is not None:
        tokenizer_data = {
            "json": tokenizer.backend_tokenizer.to_str(),
            "special_tokens": dict(tokenizer.special_tokens_map),
        }

    tmp = path.with_suffix(".tmp")
    torch.save(
        {"config": cfg.model_dump(), "state_dict": model.state_dict(), "tokenizer": tokenizer_data},
        tmp,
    )
    os.replace(tmp, path)
    return path
