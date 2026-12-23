"""Persist trained model artifacts in the portable package format."""
import json
import shutil
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast


def save_model_package(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerFast,
    model_config: dict,
    save_dir: Path,
) -> None:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_dir / "model.pt")
    with (save_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(model_config, file, indent=2, ensure_ascii=False)

    tokenizer_dir = Path(tokenizer.name_or_path)
    if tokenizer_dir.is_dir():
        for item in tokenizer_dir.iterdir():
            if item.is_file() and item.name != "manifest.json":
                shutil.copy2(item, save_dir / item.name)
    else:
        tokenizer.save_pretrained(save_dir)
