import json
from pathlib import Path
import torch

from projects.model.src.model_config import ModelConfig


def save_model_package(model: torch.nn.Module, cfg: ModelConfig, package_dir: Path, tokenizer=None):
    package_dir = Path(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)

    with (package_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg.model_dump(), f, ensure_ascii=False, indent=2)

    torch.save(model.state_dict(), package_dir / "model.pt")

    if tokenizer is not None:
        tokenizer.save_pretrained(package_dir.resolve().as_posix())