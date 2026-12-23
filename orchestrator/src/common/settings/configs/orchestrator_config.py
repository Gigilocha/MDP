from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field


# Конфиг одного проекта в стадии
class ProjectConfig(BaseModel):
    name: str
    type: str
    configs: dict[str, Path]  


# Конфиг одной стадии (например, pt)
class StageConfig(BaseModel):
    stage: str
    projects: list[ProjectConfig]  


# Главный конфиг оркестратора
class OrchConfig(BaseModel):
    experiment: str
    run: str
    pipeline: list[StageConfig] 

