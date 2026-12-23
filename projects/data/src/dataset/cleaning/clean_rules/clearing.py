import re


from dataset.cleaning.clean_rules.regulars import (
    RE_CONTROL,
    RE_HTML_BLOCKS,
    RE_HTML_COMMENT,
    RE_HTML_TAG,
    RE_EMPTY_BRACKETS,
    RE_EMPTY_QUOTES,
    make_repeats,
)


def fix_encoding(text: str) -> str | None:
    '''
    fix_encoding — чинит mojibake: когда UTF-8 байты по ошибке прочитали как latin-1 (или cp1252) и получили кракозябры. 
    Пример: 
        "ÐŸÑ€Ð¸Ð²ÐµÑ‚" → "Привет".
    '''
    for enc in ("cp1252", "latin-1"):
        try:
            fixed = text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if fixed.count("\ufffd") <= text.count("\ufffd"):
            text = fixed
            break
    return text if text.strip() else None


def strip_control(text: str, pattern: re.Pattern[str] = RE_CONTROL) -> str | None:
    '''
    strip_control — удаляет невидимые/управляющие символы по RE_CONTROL. В отличие от unicode_nfc, тут удаление, а не нормализация.
    Что удаляет (RE_CONTROL):
        C0/C1 control: \x00-\x08, \x0B, \x0C, \x0E-\x1F, \x7F-\x9F
        zero-width: \u200B (ZWSP), \uFEFF (BOM)
        bidi-маркеры: \u200E, \u200F, \u202A-\u202E, \u2066-\u2069
        word joiner: \u2060
        soft hyphen: \u00AD
    '''
    t = pattern.sub("", text)
    return t if t.strip() else None


def strip_html(
    text: str,
    blocks: re.Pattern[str] = RE_HTML_BLOCKS,
    comments: re.Pattern[str] = RE_HTML_COMMENT,
    tags: re.Pattern[str] = RE_HTML_TAG,
) -> str | None:
    '''
    strip_html — удаляет HTML: сначала <script>/<style> целиком (с содержимым), потом комментарии, потом сами теги. Содержимое тегов остаётся.
    '''
    t = blocks.sub("", text)
    t = comments.sub("", t)
    t = tags.sub("", t)
    return t if t.strip() else None


def drop_empty_brackets(text: str, pattern: re.Pattern[str] = RE_EMPTY_BRACKETS) -> str | None:
    '''
    drop_empty_brackets — удаляет пустые скобки (), [], {} (с пробелами внутри), но не трогает, если скобка прилипла к слову: print() остаётся.
    '''
    t = pattern.sub("", text)
    return t if t.strip() else None


def drop_empty_quotes(text: str, pattern: re.Pattern[str] = RE_EMPTY_QUOTES) -> str | None:
    '''
    drop_empty_quotes — удаляет пустые парные кавычки... В отличие от скобок, здесь нет (?<!\\w) — кавычки удаляются всегда...
    '''
    t = pattern.sub("", text)
    return t if t.strip() else None


def collapse_repeats(text: str, max_run: int = 3) -> str | None:
    '''
    # collapse_repeats — сжимает серии одинаковых знаков [.,!?;:-—–=*_~] до max_run подряд...
    '''
    pat = make_repeats(max_run)
    t = pat.sub(lambda m: m.group(1) * max_run, text)
    return t if t.strip() else None
