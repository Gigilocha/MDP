from pydantic import BaseModel, Field
from datetime import datetime, timezone
import json
from pathlib import Path

class ProjectRunInfo(BaseModel):
    name: str
    status: str = "completed"  # completed, failed
    duration_sec: float = 0.0

class StageRunInfo(BaseModel):
    stage: str
    status: str = "completed"
    duration_sec: float = 0.0
    projects: list[ProjectRunInfo] = []

class OrchestratorManifest(BaseModel):
    experiment: str
    run: str
    config_hash: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_duration_sec: float = 0.0
    stages: list[StageRunInfo] = []
