import json
from pathlib import Path
import torch
import yaml

from projects.model.src.builder import build_model, build_model_from_dict
from projects.model.src.model_config import ModelConfig


def load_model(config, *, device: str = "cuda") -> torch.nn.Module:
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


def load_model_package(package_dir: Path, device: str = "cuda", *, weights_only: bool = True):
    """
    Загрузка упакованной модели для инференса/оценки.
    """
    package_dir = Path(package_dir)
    config_path = package_dir / "config.json"
    weights_path = package_dir / "model.pt"
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config not found: {config_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    with config_path.open(encoding="utf-8") as file:
        config_dict = json.load(file)

    cfg = ModelConfig.model_validate(config_dict)
    model = build_model(cfg)

    try:
        state_dict = torch.load(weights_path, map_location="cuda", weights_only=weights_only)
    except TypeError:
        state_dict = torch.load(weights_path, map_location="cuda")
    model.load_state_dict(state_dict)
    del state_dict

    from transformers import PreTrainedTokenizerFast
    tokenizer = PreTrainedTokenizerFast.from_pretrained(package_dir.resolve().as_posix())

    model.to(device)
    model.eval()
    model.context_length = cfg.sequence.max_length
    return model, tokenizer