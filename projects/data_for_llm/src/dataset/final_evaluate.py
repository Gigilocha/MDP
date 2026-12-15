import pyarrow.parquet as pq
from pathlib import Path
from common.monitoring.logger import get_logger

logger = get_logger(__name__)

def verify_dataset_integrity(dataset_dir: Path, split: str, expected_tokens: int):
    """Проверяет, что data.bin и index.parquet сходятся."""
    index_path = dataset_dir / split / "index.parquet"
    bin_path = dataset_dir / split / "data.bin"
    
    if not index_path.exists() or not bin_path.exists():
        raise FileNotFoundError(f"Файлы для {split} не найдены в {dataset_dir}")

    # Проверка index
    index_total = sum(pq.read_table(index_path, columns=["length"])["length"].to_pylist())
    if index_total != expected_tokens:
        raise ValueError(f"[{split}] Ошибка: в манифесте {expected_tokens}, в index {index_total}")

    # Проверка bin
    bin_tokens = bin_path.stat().st_size // 2  # int16
    if bin_tokens != expected_tokens:
        raise ValueError(f"[{split}] Ошибка: в манифесте {expected_tokens}, в data.bin {bin_tokens}")

    logger.info("[%s] Проверка целостности пройдена (%d токенов).", split, expected_tokens)