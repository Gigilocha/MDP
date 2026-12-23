import hashlib
from common.monitoring.logger import get_logger


logger = get_logger(__name__)


def hash_exact(text: str) -> str | None:
    ''' 
    hash_exact(text: str) -> str | None:
        - точная дедупликация по хешу текста
        - на входе текст документа
        - на выходе его хеш
    '''
    if not text or not text.strip():
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Класс дедупликатора точного
class ExactDeduplicator:
    def __init__(self):
        self.seen_hashes: set[str] = set()
        self.dropped = 0

    def is_duplicate(self, text: str) -> bool:
        h = hash_exact(text)
        if h is None:
            return False  
            
        if h in self.seen_hashes:
            self.dropped += 1 
            return True
            
        self.seen_hashes.add(h)
        return False