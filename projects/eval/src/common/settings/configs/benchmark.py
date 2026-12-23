from typing import Literal, Union, Annotated
from pydantic import BaseModel, Field


# Общие поля для любого бенчмарка
class BaseBenchmark(BaseModel):
    name: str
    kind: str  # "hf" или "local"
    location: str
    subset: str | None = None
    split: str | None = None
    revision: str = "main"
    license: str | None = None
    filters: list[dict] | None = None

# Бенчмарк с выбором вариантов (Multiple Choice)
class MCBenchmark(BaseBenchmark):
    type: Literal["mc"] = "mc"
    question_field: str = "question"
    options_field: str = "options"
    answer_field: str = "answer"
    answer_format: Literal["index", "letter", "auto"] = "auto"  

# Бенчмарк со свободным ответом (QA)
class QABenchmark(BaseBenchmark):
    type: Literal["qa"] = "qa"
    question_field: str = "question"
    reference_field: str = "answer"  # эталонный ответ

# Объединяем через дискриминатор
BenchmarkSource = Annotated[
    Union[MCBenchmark, QABenchmark],
    Field(discriminator="type")
]

class LanguageBenchmarks(BaseModel):
    sources: list[BenchmarkSource]

class BenchmarkConfig(BaseModel):
    seed: int
    languages: dict[str, LanguageBenchmarks]