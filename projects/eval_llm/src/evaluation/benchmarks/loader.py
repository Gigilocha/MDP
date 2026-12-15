from typing import Iterator, Dict, Any
from datasets import load_dataset
from common.monitoring.logger import get_logger

logger = get_logger(__name__)

class BenchmarkLoader:
    """
    Загружает датасет для бенчмарка и приводит его к единому формату.
    """
    def __init__(self, config: dict):
        self.name = config.get("name", "unknown")
        self.kind = config.get("kind", "hf")
        self.location = config["location"]
        self.split = config.get("split", "test")
        self.subset = config.get("subset")
        self.question_field = config.get("question_field", "question")
        self.options_field = config.get("options_field", "options")
        self.answer_field = config.get("answer_field", "answer")
        self.max_samples = config.get("max_samples", 100)

    def load(self) -> Iterator[Dict[str, Any]]:
        """Возвращает итератор с примерами в едином формате."""
        logger.info(f"Загрузка бенчмарка: {self.name} из {self.location}")
        
        kwargs = {"split": self.split, "streaming": True}
        if self.subset:
            kwargs["name"] = self.subset
            
        if self.kind == "hf":
            ds = load_dataset(self.location, **kwargs)
        else:
            # Для локальных файлов (jsonl, parquet)
            ds = load_dataset("json", data_files=self.location, split=self.split, streaming=True)

        count = 0
        for row in ds:
            if count >= self.max_samples:
                break
                
            # Приводим к единому формату
            question = row[self.question_field]
            options = row[self.options_field]
            answer = row[self.answer_field]
            
            # Некоторые датасеты хранят answer как букву (A, B, C), а некоторые как индекс (0, 1, 2)
            # Нужно нормализовать:
            if isinstance(answer, str) and answer.isalpha():
                # Если это буква (A=0, B=1...), переводим в индекс
                answer_idx = ord(answer.upper()) - ord('A')
            elif isinstance(answer, int):
                answer_idx = answer
            else:
                logger.warning(f"Неизвестный формат ответа: {answer}")
                continue

            yield {
                "question": question,
                "options": options,
                "answer_idx": answer_idx,
            }
            count += 1