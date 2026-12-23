from pathlib import Path


class Paths:
    """Пути оркестратора. Проектам они передаются через переменные MDP_*."""

    def __init__(self, experiment: str, root: Path | None = None):
        self.root = root or Path(__file__).resolve().parents[3]
        self.experiment = self.root / "experiments" / experiment
        self.config = self.experiment / "configs" / "orchestrator.yaml"
        self.project_configs = self.experiment / "configs" / "projects"
        self.dump = self.root / "dump"
        self.cache = self.root / "cache"
        self.projects = self.root / "projects"

    def run_dir(self, number: int) -> Path:
        return self.experiment / f"run_{number:03d}"

    def next_run(self) -> int:
        numbers = [int(p.name[4:]) for p in self.experiment.glob("run_*") if p.name[4:].isdigit()]
        return max(numbers, default=0) + 1
