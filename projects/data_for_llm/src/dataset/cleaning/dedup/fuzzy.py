import hashlib
from typing import Set
from common.monitoring.logger import get_logger


logger = get_logger(__name__)


def hash_ngrams(text: str, n: int = 5) -> set[str] | None:
    ''' 
    hash_ngrams(text: str, n: int = 5) -> list[str] | None:
        - дедупликация по н граммам (n-gram), развивает текст на n-gram и хеширует каждую n-gram отдельно
        - на входе текст и количество н грамм
        - на выходе список хешей н грамм
    '''
    if not text or not text.strip():
        return None
    words = text.split()
    if len(words) < n:
        return None
    ngrams = [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]
    return {hashlib.sha256(ng.encode("utf-8")).hexdigest() for ng in ngrams}

# Класс дедупликатора по хешам
class FuzzyDeduplicator:
    def __init__(self, threshold: float = 0.8, max_size: int = 1_000_000):
        self.seen_ngrams: Set[str] = set()
        self.threshold = threshold
        self.dropped = 0
        self.max_size = max_size  # <--- ЛИМИТ ПАМЯТИ (кол-во n-грамм)

    def is_duplicate(self, text: str) -> bool:
        ngrams = hash_ngrams(text)
        if not ngrams:
            return False
            
        overlap = len(ngrams.intersection(self.seen_ngrams))
        ratio = overlap / len(ngrams)
        
        if ratio >= self.threshold:
            self.dropped += 1
            return True
            
        # Если мы еще не достигли лимита, добавляем новые n-граммы
        if len(self.seen_ngrams) < self.max_size:
            self.seen_ngrams.update(ngrams)
        else:
            # (Опционально) Логируем один раз, когда память переполнилась
            if len(self.seen_ngrams) == self.max_size:
                logger.warning("FuzzyDeduplicator: достигнут лимит памяти (%d n-грамм). Новые не добавляются.", self.max_size)
                self.max_size += 1  # чтобы лог не спамил каждый раз

        return False