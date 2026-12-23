import unicodedata
import re

from dataset.cleaning.clean_rules.regulars import (
    RE_SPACELIKE,
    RE_SPACES,
    RE_SPACE_NL,
    RE_NEWLINES
)


# Функции очистки (функции независимы, text -> text | None (исправление/выброс))
def unicode_nfc(text: str) -> str | None:
    '''
    unicode_nfc - приводит текст к Unicode-форме NFC (Normalization Form Composed).
    Смысл: один и тот же визуальный символ может быть записан разными способами, NFC сводит их к каноническому
    Пример: 
        "é" можно записать двумя способами: 
            é — один кодпоинт U+00E9 (готовая буква);
            e + U+0301 (combining acute) — два кодпоинта, выглядят так же.
        NFC склеивает второй вариант в первый: "e\u0301" → "é" (один кодпоинт). 
        Также раскладывает и заново собирает в каноническом порядке комбинирующие знаки.
    '''
    t = unicodedata.normalize("NFC", text)
    return t if t.strip() else None


def normalize_newlines(text: str) -> str | None:
    '''
    normalize_newlines — приводит все варианты перевода строки к \n: \r\n и \r → \n. Нужен первым шагом, иначе space_nl/newlines не увидят \r\n.
    '''
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    return t if t.strip() else None


def spacelike(text: str, pattern: re.Pattern[str] = RE_SPACELIKE) -> str | None:
    '''
    spacelike — заменяет юникод-пробелы на обычный " " (не удаляет, а именно заменяет). Нужен потому, что RE_SPACES ([ \t]+) не видит \u00A0 и компанию, и они «выживают» после spaces
    '''
    t = pattern.sub(" ", text)
    return t if t.strip() else None



def spaces(text: str, pattern: re.Pattern[str] = RE_SPACES) -> str | None:
    '''
    spaces — схлопывает [ \t]+ в один " ". Только пробелы и табы, переводы строк не трогает (это space_nl/newlines).
    '''
    t = pattern.sub(" ", text)
    return t if t.strip() else None


def space_nl(text: str, pattern: re.Pattern[str] = RE_SPACE_NL) -> str | None:
    '''
    space_nl — убирает пробелы вокруг перевода строки: " *\n *" → "\n". Только пробелы (" "), не табы.
    '''
    t = pattern.sub("\n", text)
    return t if t.strip() else None


def newlines(text: str, pattern: re.Pattern[str] = RE_NEWLINES) -> str | None:
    '''
    newlines — схлопывает 3 и более переводов строки в 2 (\n\n).
    Оставляет ровно одну пустую строку между абзацами.
    '''
    t = pattern.sub("\n\n", text)
    return t if t.strip() else None