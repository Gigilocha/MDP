from typing import Union, Literal, Annotated
from pydantic import BaseModel, Field, model_validator


# Конфиг данных
class FilterConfig(BaseModel):
    """Один фильтр по колонке-метке (язык, категория, стиль и т.д.)."""
    field: str                    # имя колонки в сырой строке
    value: str | list[str]        # значение или список допустимых значений

class BaseSourceConfig(BaseModel):
    """Базовый конфиг источника данных."""
    name: str
    kind: Literal["hf", "local"]          # сузил до конкретных значений
    location: str
    subset: str | None = None
    split: str | None = None
    revision: str
    license: str | None = None
    weight: float
    filters: list[FilterConfig] = Field(default_factory=list)   # пусто = без фильтра

# Дефолтный маппинг ролей для messages-формата (покрывает и ShareGPT)
_DEFAULT_ROLE_MAP = {
    "user": "user", "human": "user",
    "assistant": "assistant", "gpt": "assistant", "bot": "assistant",
    "system": "system",
}

class PTSourceConfig(BaseSourceConfig):
    """Конфиг источника для Pre-training (только текст)."""
    source_type: Literal["pt"] = "pt"
    text_field: str = "text"

class SFTSourceConfig(BaseSourceConfig):
    """Конфиг источника для SFT."""
    source_type: Literal["sft"] = "sft"
    format: Literal["fields", "messages"] = "fields"

    # --- поля для format=fields (alpaca-стиль) ---
    instruction_field: str = "instruction"
    input_field: str | None = None        # опциональный доп. контекст к инструкции
    response_field: str = "output"
    system_field: str | None = None

    # --- поля для format=messages (сюда же ShareGPT) ---
    messages_field: str = "messages"      # колонка со списком реплик
    role_field: str = "role"              # ключ роли внутри реплики
    content_field: str = "content"        # ключ текста внутри реплики
    role_map: dict[str, str] = Field(default_factory=lambda: dict(_DEFAULT_ROLE_MAP))

class AlignmentSourceConfig(BaseSourceConfig):
    """Конфиг источника для Alignment (DPO)."""
    source_type: Literal["alignment"] = "alignment"
    format: Literal["fields", "messages"] = "fields"

    prompt_field: str = "prompt"
    chosen_field: str = "chosen"
    rejected_field: str = "rejected"
    system_field: str | None = None

    # --- для format=messages (chosen/rejected = списки реплик) ---
    role_field: str = "role"
    content_field: str = "content"
    role_map: dict[str, str] = Field(default_factory=lambda: dict(_DEFAULT_ROLE_MAP))

# Объединение конфигов в Union с дискриминатором
SourceConfig = Annotated[
    Union[PTSourceConfig, SFTSourceConfig, AlignmentSourceConfig],
    Field(discriminator="source_type")
]

class LanguageConfig(BaseModel):
    """Конфиг для одного языка."""
    share: float
    profile: str
    chars_per_token: float
    sources: list[SourceConfig]

    @model_validator(mode="after")
    def check_weights_sum(self) -> "LanguageConfig":
        """Проверяет, что сумма весов источников равна 1.0."""
        total_weight = sum(src.weight for src in self.sources)
        if abs(total_weight - 1.0) > 1e-5:
            raise ValueError(
                f"Сумма весов источников для языка должна быть 1.0, получено {total_weight}. "
                f"Источники: {[src.name for src in self.sources]}"
            )
        return self
    
class DataConfig(BaseModel):
    """Конфиг данных."""
    seed: int
    shard_size_mb: int
    target_tokens: int
    val_split_ratio: float
    split_salt: str
    overshoot: float
    context_length: int 
    languages: dict[str, LanguageConfig] = Field(default_factory=dict)