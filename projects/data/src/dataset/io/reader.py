from pathlib import Path
from typing import Iterator

import pyarrow.dataset as ds


def parquet_files(path: Path) -> list[Path]:
    """Только .parquet-файлы в папке, отсортированные по имени (детерминированный порядок)."""
    if not path.exists():
        return []
    return sorted(p for p in path.glob("*.parquet") if p.is_file())


def iter_docs(path: Path, batch_size: int = 1000) -> Iterator[dict]:
    """Читает parquet батчами и отдает по одному документу. Игнорирует служебные файлы."""
    files = parquet_files(path)
    if not files:
        return
    dataset = ds.dataset(files, format="parquet")
    for batch in dataset.to_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            yield row