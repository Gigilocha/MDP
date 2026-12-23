import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from common.monitoring.logger import get_logger
from common.settings.paths import shard_glob_pattern

logger = get_logger(__name__)


def build_final_alignment_dataset(base: Path, split: str, seed: int) -> tuple[int, dict]:
    """Собирает все токенизованные пары сплита в dataset/{split}/preferences.parquet.
    Без bin-паковки: DPO учится по парам."""
    tokenized_root = base / "tokenized"
    if not tokenized_root.exists():
        raise RuntimeError(f"Нет токенизованных шардов: {tokenized_root}")

    rows = []
    dist: dict[str, dict] = {}
    for shard in sorted(tokenized_root.rglob(shard_glob_pattern())):
        if shard.parent.name != split:
            continue
        for row in pq.read_table(shard).to_pylist():
            rows.append(row)
            d = dist.setdefault(row["source"], {"pairs": 0, "tokens": 0})
            d["pairs"] += 1
            d["tokens"] += len(row["prompt_ids"]) + len(row["chosen_ids"])

    random.Random(seed).shuffle(rows)

    out_dir = base / "dataset" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        pq.write_table(pa.Table.from_pylist(rows),
                       out_dir / "preferences.parquet",
                       compression="zstd")
    else:
        logger.warning("[%s] 0 пар — preferences.parquet не создан", split)

    logger.info("[%s] preferences.parquet: %d пар из %d источников",
                split, len(rows), len(dist))
    return len(rows), dist


def collect_alignment_output_files(dataset_dir: Path) -> dict:
    """Размеры preferences.parquet по сплитам (для манифеста)."""
    splits: dict[str, dict] = {}
    total = 0
    for p in sorted(dataset_dir.rglob("preferences.parquet")):
        size = p.stat().st_size
        splits[p.parent.relative_to(dataset_dir).as_posix()] = {
            "preferences_parquet": p.relative_to(dataset_dir).as_posix(),
            "size_bytes": size,
        }
        total += size
    if not splits:
        logger.warning("Не найдено ни одного preferences.parquet в %s", dataset_dir)
    return {
        "data_bin_size_bytes": 0,
        "index_parquet_size_bytes": total,
        "splits": splits,
    }