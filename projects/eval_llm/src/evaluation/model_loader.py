import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import PreTrainedTokenizerFast

from model.utils.build_model import build_model
from common.monitoring.logger import get_logger

logger = get_logger(__name__)  # было get_logger(name) — NameError

_CONTEXT_KEYS = ("context_length", "block_size", "max_seq_len", "n_ctx", "seq_len")


def load_model(model_dir: Path, device: str = "cuda"):
    """Загружает кастомную модель и токенизатор из папки-пакета (артефакт проекта llm)."""
    model_dir = Path(model_dir)
    logger.info("Загрузка модели из %s", model_dir)

    with open(model_dir / "config.json", encoding="utf-8") as f:
        config_dict = json.load(f)

    model_params = SimpleNamespace(**config_dict["model"])
    attention_params = SimpleNamespace(**config_dict["attention"])
    mlp_params = SimpleNamespace(**config_dict["mlp"])
    config_obj = SimpleNamespace(
        model=SimpleNamespace(model=model_params, attention=attention_params, mlp=mlp_params)
    )

    model = build_model(config_obj)

    # cpu + weights_only: безопасно и без лишних GPU-копий до сборки модели
    state_dict = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    del state_dict

    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir.resolve().as_posix())

    model.to(device)
    model.eval()

    # лимит контекста для защиты генерации от выхода за позиционки
    ctx = next((getattr(model_params, k) for k in _CONTEXT_KEYS if hasattr(model_params, k)), None)
    model.context_length = ctx
    if ctx is None:
        logger.warning("context_length не найден в config.json — генерация без защиты по длине")

    return model, tokenizer