from typing import Dict, Iterator, Any
from common.monitoring.logger import get_logger

logger = get_logger(__name__)

class ProportionalSampler:
    """
    Взвешенный балансировщик, который берет документы из итераторов,
    сохраняя пропорции в токенах.
    """
    def __init__(self, iterators: Dict[str, Iterator[dict]], target_budgets: Dict[str, int]):
        self.iterators = iterators
        self.target_budgets = target_budgets
        self.written_tokens = {lang: 0 for lang in target_budgets}
        self.active_langs = list(iterators.keys())

    def get_next(self) -> dict | None:
        """Возвращает следующий документ из самого 'отстающего' потока."""
        if not self.active_langs:
            return None

        # 1. Выбираем язык с наименьшим прогрессом (в процентах)
        lang = min(
            self.active_langs,
            key=lambda l: self.written_tokens[l] / self.target_budgets[l] if self.target_budgets[l] > 0 else 1.0
        )

        # 2. Пытаемся получить документ
        try:
            doc = next(self.iterators[lang])
        except StopIteration:
            # Источник закончился — удаляем его
            logger.info("Источник %s закончился. Осталось: %s", lang, self.active_langs)
            self.active_langs.remove(lang)
            return self.get_next()  # Рекурсивно пробуем следующий

        # 3. Обновляем счетчик токенов
        num_tokens = len(doc["tokens"])
        self.written_tokens[lang] += num_tokens

        # 4. Если бюджет исчерпан — удаляем язык
        if self.written_tokens[lang] >= self.target_budgets[lang]:
            logger.info("Бюджет %s исчерпан (%d/%d).", lang, self.written_tokens[lang], self.target_budgets[lang])
            self.active_langs.remove(lang)

        return doc