import re


# Регулярные выражения для очистки текста
# Невидимые символы (удалить)
RE_CONTROL = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F"
    r"\u200B\u200E\u200F\u202A-\u202E\u2060\u2066-\u2069\uFEFF\u00AD]"
)

# Пробелоподобные символы (заменить на обычный пробел, не удалять)
RE_SPACELIKE = re.compile(r"[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]")

# Пробелы и переводы строк (только проза)
RE_SPACES   = re.compile(r"[ \t]+")    # замена: " "
RE_SPACE_NL = re.compile(r" *\n *")    # замена: "\n"
RE_NEWLINES = re.compile(r"\n{3,}")    # замена: "\n\n"

# Повторы знаков — фабрика (max_run задаётся на старте)
def make_repeats(max_run: int = 3) -> re.Pattern[str]:
    return re.compile(rf"([.,!?;:\-—–=*_~])\1{{{max_run},}}")

# Пустые скобки и кавычки
RE_EMPTY_BRACKETS = re.compile(r"(?<!\w)\(\s*\)|(?<!\w)\[\s*\]|(?<!\w)\{\s*\}")
RE_EMPTY_QUOTES   = re.compile(r"«\s*»|„\s*“|“\s*”|‘\s*’|‹\s*›")

# HTML-теги
RE_HTML_BLOCKS  = re.compile(r"<(script|style)\b.*?</\1\s*>", re.I | re.S)
RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_HTML_TAG = re.compile(
    r"</?(?:p|br|div|span|a|b|i|u|em|strong|h[1-6]|ul|ol|li|table|thead|tbody|"
    r"tr|td|th|img|hr|font|center|blockquote|pre|code|sup|sub|small)\b[^<>]*>",
    re.I,
)
