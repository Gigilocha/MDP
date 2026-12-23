from pathlib import Path


# Корень проекта
PROJECT_ROOT = Path(__file__).parents[3].resolve()


# Константы для имен файлов
CHECKPOINT_PREFIX = "checkpoint_"
CHECKPOINT_SUFFIX = ".pt"
MANIFEST_PREFIX = "manifest_"
MANIFEST_SUFFIX = ".json"


# Функции создания названий файлов чекпоитов
def checkpoint_file_name(checkpoint_index: int) -> str:
    return f"{CHECKPOINT_PREFIX}{checkpoint_index}{CHECKPOINT_SUFFIX}"


# Функция получения имени файла манифеста
def manifest_file_name(stage: str) -> str:
    return f"{MANIFEST_PREFIX}{stage}{MANIFEST_SUFFIX}"


# Утилита для создания папок 
def ensure_dir_exists(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)