import sys
from pathlib import Path

_SHARED_MODEL_SRC = Path(__file__).resolve().parents[3] / "model_core" / "src"
if str(_SHARED_MODEL_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_MODEL_SRC))

import argparse
import torch
from pathlib import Path
import json

from src.common.settings import get_config
from src.common.monitoring.logger import setup_logger
from model_core import load_model_package
load_model = load_model_package
from src.evaluation.generate.engine import generate_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", type=str, default="pt", help="pt, sft, alignment")
    parser.add_argument("--prompts-file", type=str, default=None, help="Путь к txt файлу с промптами (по одному на строку)")
    parser.add_argument("--prompt", type=str, default="Москва — это", help="Один промпт (если не указан файл)")
    args = parser.parse_args()

    logger = setup_logger("human_check", Path("outputs/logs/human_check.log"))
    config = get_config(args.model_type)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Загружаем модель
    model, tokenizer = load_model(Path(config.env.model_dir), device=device)

    # 2. Собираем список промптов
    prompts = []
    if args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    else:
        prompts = [args.prompt]

    # 3. Генерируем
    logger.info(f"Генерация для {len(prompts)} промптов...")
    for i, prompt in enumerate(prompts):
        result = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            gen_config=config.generate,
            device=device
        )
        
        print("\n" + "="*50)
        print(f"Промпт {i+1}: {prompt}")
        print("-" * 50)
        print(result.text)
        print("="*50)

    logger.info("Готово!")

if __name__ == "__main__":
    main()