from functools import partial
from typing import Callable

from dataset.cleaning.clean_rules.clearing import (
    fix_encoding,
    strip_control,
    strip_html,
    drop_empty_brackets,
    drop_empty_quotes,
    collapse_repeats
)
from dataset.cleaning.clean_rules.normalization import (
    unicode_nfc,
    normalize_newlines,
    spacelike,
    spaces,
    space_nl,
    newlines
)
from dataset.cleaning.clean_rules.filtration import (
    quality,
    code_quality,
    language_id,
    make_min_length
)


'''
Заметка:
    Файл registry.py содержит реестр правил очистки. 
    Собирает правила очистки под профиль языка и сохраняет статистику по каждому правилу
    (сколько раз вызвано, сколько раз изменило текст, сколько раз дропнуло None, первые 20 сэмплов).

    REGISTRY: имя из YAML → фабрика правила.
        Фабрика принимает параметры из YAML (**params) и возвращает готовое правило Callable[[str], str | None].

    REGISTRY_ORDER: единственный источник правды для порядка вызова.
        YAML задаёт только enabled и параметры, но НЕ порядок.
'''


# Псевдоним типа для функции
Rule = Callable[[str], str | None]


# Без параметров — фабрика просто возвращает функцию
REGISTRY: dict[str, Callable[..., Rule]] = {
    "normalize_newlines":  lambda: normalize_newlines,
    "fix_encoding":        lambda: fix_encoding,
    "unicode_nfc":         lambda: unicode_nfc,
    "strip_control":       lambda: strip_control,
    "strip_html":          lambda: strip_html,
    "spacelike":           lambda: spacelike,
    "spaces":              lambda: spaces,
    "space_nl":            lambda: space_nl,
    "newlines":            lambda: newlines,
    "drop_empty_brackets": lambda: drop_empty_brackets,
    "drop_empty_quotes":   lambda: drop_empty_quotes,

    # С параметрами — partial
    "make_min_length":     lambda min_chars=512: make_min_length(min_chars=min_chars),
    "collapse_repeats":    lambda max_run=3: partial(collapse_repeats, max_run=max_run),
    "quality":             lambda **kw: partial(quality, **kw),
    "code_quality":        lambda **kw: partial(code_quality, **kw),

    # language_id: expected_lang подставит Cleaner, остальное — из YAML
    "language_id":         lambda **kw: partial(language_id, **kw),
}


# Порядок вызова функций
REGISTRY_ORDER: list[str] = [
    "normalize_newlines", 
    "fix_encoding", 
    "unicode_nfc", 
    "strip_control", 
    "code_quality",
    "strip_html", 
    "spacelike", 
    "spaces",
    "space_nl",
    "newlines",
    "drop_empty_brackets",
    "drop_empty_quotes",
    "collapse_repeats", 
    "make_min_length",
    "language_id", 
    "quality",
]