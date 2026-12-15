from typing import Callable

from dataset.cleaning.clean_rules.clean_models.lang_detection import detect


# Правила фильтрации
def make_min_length(min_chars: int) -> Callable[[str], str | None]:
    """Фабрика: дропает текст, если он короче min_chars."""
    def _min_length(text: str) -> str | None:
        if len(text) < min_chars:
            return None
        return text
    return _min_length


def quality(
    text: str, 
    min_alpha_ratio: float = 0.6,
    min_unique_ratio: float = 0.3,
    max_digit_ratio: float = 0.1,
    min_word_length: float = 2.0,
    max_word_length: float = 15.0
) -> str | None:
    '''
    Комплексный фильтр качества текста.
    - min_alpha_ratio: доля букв среди видимых символов (отсекает таблицы/логи)
    - min_unique_ratio: доля уникальных слов (отсекает спам и повторы)
    - max_digit_ratio: доля цифр (отсекает дампы данных)
    - min/max_word_length: средняя длина слова (отсекает обрывки и мусор)
    '''
    # 1. Доля букв (базовая проверка)
    letters = sum(c.isalpha() for c in text)
    visible = sum(not c.isspace() for c in text) or 1
    if (letters / visible) < min_alpha_ratio:
        return None

    # 2. Доля цифр
    digits = sum(c.isdigit() for c in text)
    if (digits / len(text)) > max_digit_ratio:
        return None

    words = text.split()
    if not words:
        return None

    # 3. Уникальность слов
    unique_ratio = len(set(words)) / len(words)
    if unique_ratio < min_unique_ratio:
        return None

    # 4. Средняя длина слова
    mean_len = sum(len(w) for w in words) / len(words)
    if not (min_word_length <= mean_len <= max_word_length):
        return None

    return text


def code_quality(
    text: str,
    min_ascii_ratio: float = 0.7,
    min_punct_ratio: float = 0.05,
) -> str | None:
    """Фильтр для кода: отсекает документы с большим количеством не-ASCII текста."""
    if not text:
        return None
        
    # 1. Доля ASCII (латиница, цифры, базовая пунктуация)
    ascii_count = sum(1 for c in text if c.isascii())
    if (ascii_count / len(text)) < min_ascii_ratio:
        return None
        
    # 2. Доля символов кода (скобки, операторы)
    code_chars = set("(){}[]=+-*/<>!&|;:.,")
    punct_count = sum(1 for c in text if c in code_chars)
    if (punct_count / len(text)) < min_punct_ratio:
        return None
        
    return text


def language_id(text: str, expected_lang: str, min_confidence: float, sample_chars: int) -> str | None: 
    '''
    language_id(text, expected_lang, min_confidence, sample_chars):
        - на вход идёт префикс длиной sample_chars (детектору хватает);
        - пробелы/переводы строк схлопываются в один пробел — fasttext
        ожидает одну строку;
        - conf < min_confidence → None (не уверен);
        - detected != expected_lang → None (несовпадение);
        - иначе исходный text (правило не меняет содержимое и метку).
    '''
    sample = " ".join(text[:sample_chars].split())
    detected, conf = detect(sample)

    if conf < min_confidence:
        return None
    if detected != expected_lang:
        return None
    return text