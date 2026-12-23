import fasttext
from common.settings import get_env_settings
from functools import lru_cache


# Загрузка сторонних моделей для фильтрации и их функции
@lru_cache(maxsize=1)
def _load_model() -> fasttext.FastText._FastText:
    '''
    Ленивая загрузка fasttext-модели (lru_cache, maxsize=1) — файл читается
    один раз за процесс. Путь берётся из окружения: FASTTEXT_LANG_MODEL.
    '''
    env = get_env_settings()
    path = env.fasttext_lang_model
    if not path:
        raise RuntimeError("FASTTEXT_LANG_MODEL is not set in .env")
    if not path.exists():
        raise RuntimeError(f"FASTTEXT model not found: {path}")
    return fasttext.load_model(str(path))

def detect(text: str) -> tuple[str, float]:
    '''
    detect(text) -> (lang, conf):
        - текст без букв (цифры, пунктуация) → ("", 0.0), без вызова модели;
        - метка из predict очищается от префикса "__label__";
        - уверенность приводится к float (не np.float32).
    '''
    if not any(c.isalpha() for c in text):
        return "", 0.0
    model = _load_model()
    labels, probs = model.predict(text, k=1)
    return labels[0].removeprefix("__label__"), float(probs[0])