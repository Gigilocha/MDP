import json
import torch
from pathlib import Path
from transformers import PreTrainedTokenizerFast

from src.model.architectures.registry import ARCHITECTURE_REGISTRY
from src.common.monitoring.logger import get_logger

logger = get_logger(__name__)


"""
Заметка:
    
"""


def load_model_from_package(package_dir: Path, device: str = "cuda"):
    logger.info(f"Загрузка модели из пакета: {package_dir}")

    if not package_dir.exists():
        raise FileNotFoundError(f"Папка модели не найдена: {package_dir}")

    # 1. Загружаем конфиг
    config_path = package_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Конфиг модели не найден: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    # 2. Достаем архитектуру
    arch_name = config_dict.get("model", {}).get("architecture")
    if arch_name is None:
        raise ValueError("В config.json не указана архитектура модели (model.architecture)")

    arch_cls = ARCHITECTURE_REGISTRY.get(arch_name)
    if arch_cls is None:
        raise ValueError(f"Неизвестная архитектура: {arch_name}")

    # 3. Собираем модель
    model = arch_cls(
        vocab_size=config_dict["model"]["vocab_size"],
        num_layers=config_dict["model"]["num_layers"],
        hidden_size=config_dict["model"]["hidden_size"],
        head_dim=config_dict["attention"]["head_dim"],
        num_heads=config_dict["attention"]["num_heads"],
        num_kv_heads=config_dict["attention"]["num_kv_heads"],
        use_qk_norm=config_dict["attention"]["use_qk_norm"],
        qk_norm_eps=config_dict["attention"]["qk_norm_eps"],
        rope_theta=config_dict["attention"]["rope_theta"],
        max_position_embeddings=config_dict["model"]["max_position_embeddings"],
        intermediate_size=config_dict["mlp"]["intermediate_size"],
        norm_eps=config_dict["normalization"]["eps"],
        tie_word_embeddings=config_dict["model"]["tie_word_embeddings"],
        attention_type=config_dict["attention"]["type"],
        mlp_type=config_dict["mlp"]["type"],
        norm_type=config_dict["normalization"]["type"],
    )

    # 4. Загружаем веса
    weights_path = package_dir / "model.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Веса модели не найдены: {weights_path}")

    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)

    # 5. Загружаем токенизатор
    tokenizer = PreTrainedTokenizerFast.from_pretrained(package_dir.resolve().as_posix())

    # 6. На устройство и eval
    model.to(device)
    model.eval()

    logger.info(f"Модель загружена: {arch_name}, параметров: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    return model, tokenizer