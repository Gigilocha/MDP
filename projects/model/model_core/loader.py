import json
from pathlib import Path
import torch
import yaml

from model_core.builder import build_model, build_model_from_dict
from model_core.model_config import ModelConfig


def load_model(config, *, device: str = "cpu") -> torch.nn.Module:
    """
    Загрузка модели по конфигу для обучения.
    config: ModelConfig | dict | str | Path (yaml/json)
    """
    if isinstance(config, ModelConfig):
        cfg = config
    elif isinstance(config, dict):
        cfg = ModelConfig.model_validate(config)
    elif isinstance(config, (str, Path)):
        path = Path(config)
        with path.open(encoding="utf-8") as f:
            if path.suffix in (".yaml", ".yml"):
                raw = yaml.safe_load(f)
            else:
                raw = json.load(f)
        cfg = ModelConfig.model_validate(raw)
    else:
        raise TypeError(f"Unsupported config type: {type(config)}")

    model = build_model(cfg)
    return model.to(device)


def load_model_package(path: Path, device: str = "cpu"):
    """Загрузка готовой модели из одного файла. Возвращает (model, tokenizer | None)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model package not found: {path}")

    package = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.model_validate(package["config"])
    model = build_model(cfg)
    model.load_state_dict(package["state_dict"])

    tokenizer = None
    if package["tokenizer"] is not None:
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast

        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer.from_str(package["tokenizer"]["json"]),
            **package["tokenizer"]["special_tokens"],
        )

    model.to(device)
    model.eval()
    model.context_length = cfg.sequence.max_length
    return model, tokenizer
