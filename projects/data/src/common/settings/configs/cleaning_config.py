from pydantic import BaseModel


# Конфиг правил очистки текста
class RuleConfig(BaseModel):
    enabled: bool = True
    model_config = {"extra": "allow"} # Дополнительные параметры конкретных правил (max_run, min_confidence и т.д.)

class ProseRules(BaseModel):
    make_min_length: RuleConfig | None=None
    normalize_newlines: RuleConfig | None = None
    fix_encoding: RuleConfig | None = None
    unicode_nfc: RuleConfig | None = None
    strip_control: RuleConfig | None = None
    strip_html: RuleConfig | None = None
    spacelike: RuleConfig | None = None
    spaces: RuleConfig | None = None
    space_nl: RuleConfig | None = None
    newlines: RuleConfig | None = None
    drop_empty_brackets: RuleConfig | None = None
    drop_empty_quotes: RuleConfig | None = None
    collapse_repeats: RuleConfig | None = None
    language_id: RuleConfig | None = None
    quality: RuleConfig | None = None

class CodeRules(BaseModel):
    normalize_newlines: RuleConfig | None = None
    unicode_nfc: RuleConfig | None = None
    strip_control: RuleConfig | None = None

class CleaningConfig(BaseModel):
    # опционально: стадия может не определять code_rules
    prose_rules: ProseRules | None = None
    code_rules: CodeRules | None = None