import os
from pathlib import Path

ALL_STAGES = ("pt", "mid", "sft", "align", "rlvr")


class Paths:
    """Все пути проекта model для одной стадии. Единственное место, где они формируются.

    Переопределяются переменными окружения, поэтому проект запускается и без оркестратора.
    """

    PROJECT = "model"

    def __init__(self, stage: str):
        if stage not in ALL_STAGES:
            raise ValueError(f"Неизвестная стадия: {stage}. Доступны: {ALL_STAGES}")
        self.stage = stage
        self.root = Path(__file__).resolve().parents[3]
        experiment = self.root / "experiments" / "experiment_001"
        self.configs = self._env("MDP_CONFIG_DIR", experiment / "configs" / "projects")
        self.run = self._env("MDP_RUN_DIR", experiment / "run_001")
        self.dump = self._env("MDP_DUMP_DIR", self.root / "dump")
        self.cache = self._env("MDP_CACHE_DIR", self.root / "cache") / "data"

    @staticmethod
    def _env(name: str, default: Path) -> Path:
        return Path(os.environ.get(name) or default).resolve()

    @property
    def config_dir(self) -> Path:
        return self.configs / self.PROJECT

    def work_dir(self, project: str | None = None, stage: str | None = None) -> Path:
        return self.dump / (stage or self.stage) / (project or self.PROJECT)

    @property
    def manifest(self) -> Path:
        return self.run / "manifests" / self.stage / f"{self.PROJECT}.json"

    def model_file(self, stage: str | None = None) -> Path:
        return self.run / "models" / (stage or self.stage) / "model.pt"

    @property
    def prev_stage(self) -> str | None:
        index = ALL_STAGES.index(self.stage)
        return os.environ.get("MDP_PREV_STAGE") or (ALL_STAGES[index - 1] if index else None)
