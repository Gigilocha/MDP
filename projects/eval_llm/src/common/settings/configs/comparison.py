from typing import Literal
from pydantic import BaseModel, ConfigDict


class ComparisonModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # "hf " -> "hf"
    name: str
    kind: Literal["hf", "local"]
    path: str
    revision: str = "main"


class ComparisonConfig(BaseModel):
    enabled: bool = False
    models: list[ComparisonModel] = []