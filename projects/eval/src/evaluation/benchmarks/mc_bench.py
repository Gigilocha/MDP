import torch
import torch.nn.functional as F
from typing import Dict, Any
from common.monitoring.logger import get_logger
from .base import BaseBenchmark
from .loader import BenchmarkLoader

logger = get_logger(__name__)

class MultipleChoiceBenchmark(BaseBenchmark):
    def __init__(self, config: dict):
        self.loader = BenchmarkLoader(config)
        self.name = config.get("name", "mc_benchmark")
        self.max_samples = config.get("max_samples", 100)

    @torch.no_grad()
    def evaluate(self, model, tokenizer, device: str = "cuda") -> Dict[str, Any]:
        logger.info(f"Запуск бенчмарка: {self.name} (макс. примеров: {self.max_samples})")
        
        correct = 0
        total = 0
        
        # Получаем итератор с примерами
        for i, item in enumerate(self.loader.load()):
            if i >= self.max_samples:
                break
                
            question = item["question"]
            options = item["options"]
            answer_idx = item["answer_idx"]
            
            best_loss = float("inf")
            best_idx = -1
            
            # Проверяем каждый вариант ответа
            for opt_idx, option in enumerate(options):
                # Склеиваем вопрос и ответ
                text = f"{question} {option}"
                
                # Токенизируем
                inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
                input_ids = inputs["input_ids"]
                
                # Нам нужно понять, где заканчивается вопрос и начинается ответ.
                # Для простоты (и скорости) мы считаем loss на ВСЕМ тексте, 
                # но так как вопрос одинаковый, он не влияет на выбор.
                # (В идеале нужно маскировать вопрос, но для HellaSwag это не критично).
                
                # Сдвиг для labels
                labels = input_ids.clone()
                labels[:, :-1] = input_ids[:, 1:]
                labels[:, -1] = -100
                
                # Forward
                logits = model(input_ids)
                
                # Считаем средний loss (чем ниже, тем вероятнее)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                    reduction='mean'
                )
                
                if loss.item() < best_loss:
                    best_loss = loss.item()
                    best_idx = opt_idx
            
            # Проверяем, угадали ли
            if best_idx == answer_idx:
                correct += 1
            total += 1
            
            # Логируем прогресс
            if total % 10 == 0:
                logger.info(f"  Обработано: {total}/{self.max_samples}, Accuracy: {correct/total:.2%}")

        accuracy = correct / total if total > 0 else 0.0
        logger.info(f"Бенчмарк {self.name} завершен. Accuracy: {accuracy:.2%} ({correct}/{total})")
        
        return {
            "name": self.name,
            "accuracy": accuracy,
            "correct": correct,
            "total": total
        }