# src/model/packager.py
import json
import torch
import shutil
from pathlib import Path
from transformers import PreTrainedTokenizerFast
from common.monitoring.logger import get_logger

logger = get_logger(__name__)


"""
Заметка: 

"""


def save_model_package(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerFast,
    model_config: dict,
    save_dir: Path
):

    # Создание директории
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Веса
    torch.save(model.state_dict(), save_dir / "model.pt")
    
    # Конфиг архитектуры
    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2, ensure_ascii=False)
            
    # Токенизатор (копируем папку целиком)
    tokenizer_dir = Path(tokenizer.name_or_path) # путь, откуда загружен
    if tokenizer_dir.exists():
        for item in tokenizer_dir.iterdir():
            if item.is_file() and item.name != "manifest.json": 
                shutil.copy(item, save_dir / item.name)
    else:
        # Fallback, если токенизатор в памяти
        tokenizer.save_pretrained(save_dir)
    
    logger.info(f"Модель упакована и сохранена в {save_dir}")