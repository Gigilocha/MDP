import sys
from pathlib import Path

_SHARED_MODEL_SRC = Path(__file__).resolve().parents[3] / "model_core" / "src"
if str(_SHARED_MODEL_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_MODEL_SRC))

import torch
from pathlib import Path

from src.common.settings import get_config
from src.common.monitoring.logger import setup_logger
from model_core import load_model_package
load_model = load_model_package
from src.evaluation.generate.engine import generate_text

def main():
    logger = setup_logger("chat", Path("outputs/logs/chat.log"))
    config = get_config("sft") # Обычно чат нужен для SFT или DPO, но можно и для PT
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Загрузка модели...")
    model, tokenizer = load_model(Path(config.env.model_dir), device=device)
    
    print("\n=== Чат запущен ===")
    print("Введите 'exit' или 'quit' для выхода.\n")

    while True:
        try:
            user_input = input("Вы: ")
            if user_input.lower() in ["exit", "quit"]:
                break
                
            # Форматируем промпт под стиль SFT
            prompt = f"<|user_start|>\n{user_input}\n<|assistant_start|>\n"
            
            print("Ассистент: ", end="", flush=True)
            result = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                gen_config=config.generate,
                device=device
            )
            print(result.text)
            print()
            
        except KeyboardInterrupt:
            print("\nВыход...")
            break

if __name__ == "__main__":
    main()