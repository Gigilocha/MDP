from abc import ABC, abstractmethod

class BaseBenchmark(ABC):
    @abstractmethod
    def evaluate(self, model, tokenizer, device="cuda") -> dict:
        """Возвращает словарь с результатами."""
        pass