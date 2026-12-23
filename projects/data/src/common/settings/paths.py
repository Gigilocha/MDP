import os
from pathlib import Path

ALL_STAGES = ("pt", "mid", "sft", "align", "rlvr")



# Корень проекта
PROJECT_ROOT = Path(__file__).parents[3].resolve()

# Версия раскладки. Меняешь вложенность — бампаешь, все шаги инвалидируются.
LAYOUT_VERSION = "v2"

STAGES = ALL_STAGES
STEPS = ("cleaning", "tokenizer", "tokenization", "dataset")

# Директории шагов
CLEANED_DIR = "cleaned"
TOKENIZER_DIR = "tokenizer"
TOKENIZER_SAMPLE_DIR = "tokenizer_sample"
TOKENIZED_DIR = "tokenized"
DATASET_DIR = "dataset"
RUNS_DIR = "runs"
DROPPED_DIR = "dropped_samples"

# Шарды: единый префикс для writer и reader
SHARD_PREFIX = "shard_"
SHARD_SUFFIX = ".parquet"

# ЕДИНЫЙ источник правды: шаг → (папка, имя манифеста)
STEP_MANIFESTS: dict[str, tuple[str, str]] = {
    "cleaning":     (CLEANED_DIR,   "cleaning_manifest.json"),
    "tokenizer":    (TOKENIZER_DIR, "tokenizer_manifest.json"),
    "tokenization": (TOKENIZED_DIR, "tokenization_manifest.json"),
    "dataset":      (DATASET_DIR,   "dataset_manifest.json"),
}

PIPELINE_MANIFEST_NAME = "pipeline_manifest.json"
SAMPLE_MANIFEST_NAME = "tokenizer_sample_manifest.json"
SUCCESS_MARKER_NAME = "success.json"


# --- стадии ---

def stage_dir(base: Path, stage: str) -> Path:
    """output/pt, output/sft, output/align. Токенизатор живёт на корне base."""
    return base / stage


# --- манифесты ---

def step_manifest_path(base: Path, step: str) -> Path:
    folder, name = STEP_MANIFESTS[step]
    return base / folder / name


def step_manifest_relpath(step: str) -> str:
    return Path(*STEP_MANIFESTS[step]).as_posix()


def pipeline_manifest_path(base: Path) -> Path:
    return base / PIPELINE_MANIFEST_NAME


def run_manifest_path(base: Path, run_id: str) -> Path:
    return base / RUNS_DIR / run_id / PIPELINE_MANIFEST_NAME


def tokenizer_sample_manifest_path(base: Path) -> Path:
    return base / TOKENIZER_SAMPLE_DIR / SAMPLE_MANIFEST_NAME


# Совместимость со старыми импортами — делегируют в step_manifest_path
def cleaned_manifest_path(base: Path) -> Path:
    return step_manifest_path(base, "cleaning")


def tokenizer_manifest_path(base: Path) -> Path:
    return step_manifest_path(base, "tokenizer")


def tokenized_manifest_path(base: Path) -> Path:
    return step_manifest_path(base, "tokenization")


def dataset_manifest_path(base: Path) -> Path:
    return step_manifest_path(base, "dataset")


# --- артефакты ---

def shard_filename(shard_index: int) -> str:
    return f"{SHARD_PREFIX}{shard_index:04d}{SHARD_SUFFIX}"


def shard_glob_pattern() -> str:
    return f"{SHARD_PREFIX}*{SHARD_SUFFIX}"


def cleaned_dir(base: Path, lang: str, split: str) -> Path:
    return base / CLEANED_DIR / lang / split


def cleaned_split_dir(base: Path, split: str) -> Path:
    return base / CLEANED_DIR / split


def cleaned_source_split_dir(base: Path, lang: str, source: str, split: str) -> Path:
    return base / CLEANED_DIR / lang / source / split


def success_marker_path(base: Path, lang: str, source: str, split: str) -> Path:
    return cleaned_source_split_dir(base, lang, source, split) / SUCCESS_MARKER_NAME


def tokenized_source_split_dir(base: Path, lang: str, source: str, split: str) -> Path:
    return base / TOKENIZED_DIR / lang / source / split


def tokenizer_sample_dir(base: Path) -> Path:
    return base / TOKENIZER_SAMPLE_DIR


def tokenizer_dir(base: Path) -> Path:
    return base / TOKENIZER_DIR


def dataset_dir(base: Path, split: str) -> Path:
    return base / DATASET_DIR / split


def dropped_samples_dir(base: Path, lang: str) -> Path:
    return base / CLEANED_DIR / DROPPED_DIR / lang


def run_dir(base: Path, run_id: str) -> Path:
    return base / RUNS_DIR / run_id

# --- пути проекта в общей раскладке MDP ---

class Paths:
    """Все пути проекта data для одной стадии. Единственное место, где они формируются.

    Переопределяются переменными окружения, поэтому проект запускается и без оркестратора.
    """

    PROJECT = "data"

    def __init__(self, stage: str):
        if stage not in ALL_STAGES:
            raise ValueError(f"Неизвестная стадия: {stage}. Доступны: {ALL_STAGES}")
        self.stage = stage
        self.root = Path(__file__).resolve().parents[5]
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

    def export_env(self) -> None:
        """Передаёт пути внутреннему pipeline DATA через переменные, которые читает EnvSettings."""
        work = self.work_dir()
        config = self.config_dir
        os.environ.update({
            "OUTPUT_DIR": str(work),
            "LOGS_DIR": str(work / "logs"),
            "MANIFESTS_DIR": str(work / "manifests"),
            "STAGES_MANIFESTS_DIR": str(work / "manifests"),
            "CONFIGS_DIR": str(config),
            "DATA_CONFIG": str(config / self.stage / "data.yaml"),
            "CLEANING_CONFIG": str(config / self.stage / "cleaning.yaml"),
            "TOKENIZER_CONFIG": str(config / "tokenizer.yaml"),
            "HF_HOME": str(self.cache / "huggingface"),
        })
