from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from common.monitoring.logger import get_logger
from common.settings.paths import (
    shard_filename,
    shard_glob_pattern,
    tokenized_source_split_dir,
)

logger = get_logger(__name__)

SCHEMA = pa.schema([
    ("id", pa.string()),
    ("source", pa.string()),
    ("language", pa.string()),
    ("prompt_ids", pa.list_(pa.int32())),
    ("chosen_ids", pa.list_(pa.int32())),
    ("rejected_ids", pa.list_(pa.int32())),
])


def render_prompt_text(messages: list[dict]) -> str:
    """Рендер промпта в текст с маркерами ролей + хвост под ответ."""
    parts = []
    for m in messages:
        role = m["role"]
        if role == "user":
            parts.append(f"<|user_start|>\n{m['content']}")
        elif role == "system":
            parts.append(m["content"])   # без маркера: system-токена может не быть в словаре
    return "\n".join(parts) + "\n<|assistant_start|>\n"


def run_dpo_tokenization(tokenizer, base: Path, config) -> dict:
    """Токенизует DPO-пары из cleaned-шардов в tokenized-шарды с массивами ids."""
    context_length = config.data.context_length
    cleaned_root = base / "cleaned"
    if not cleaned_root.exists():
        raise RuntimeError(f"Нет cleaned-шардов: {cleaned_root}")

    stats: dict[str, dict] = {}

    for split in ("train", "val"):
        pairs = 0
        dropped_long = 0
        tokens = 0

        for lang_dir in sorted(cleaned_root.iterdir()):
            if not lang_dir.is_dir() or lang_dir.name == "dropped_samples":
                continue
            for src_dir in sorted(lang_dir.iterdir()):
                split_dir = src_dir / split
                if not split_dir.is_dir():
                    continue
                rows = []
                for shard in sorted(split_dir.glob(shard_glob_pattern())):
                    for row in pq.read_table(shard).to_pylist():
                        prompt_ids = tokenizer.encode(
                            render_prompt_text(row["prompt"]),
                            add_special_tokens=False,
                        )
                        chosen_ids = tokenizer.encode(
                            row["chosen"] + "\n<|assistant_end|>",
                            add_special_tokens=False,
                        )
                        rejected_ids = tokenizer.encode(
                            row["rejected"] + "\n<|assistant_end|>",
                            add_special_tokens=False,
                        )
                        if len(prompt_ids) + max(len(chosen_ids), len(rejected_ids)) > context_length:
                            dropped_long += 1
                            continue
                        rows.append({
                            "id": row["id"],
                            "source": row["source"],
                            "language": row["language"],
                            "prompt_ids": prompt_ids,
                            "chosen_ids": chosen_ids,
                            "rejected_ids": rejected_ids,
                        })
                if not rows:
                    continue
                out_dir = tokenized_source_split_dir(base, lang_dir.name, src_dir.name, split)
                out_dir.mkdir(parents=True, exist_ok=True)
                pq.write_table(
                    pa.Table.from_pylist(rows, schema=SCHEMA),
                    out_dir / shard_filename(0),
                    compression="zstd",
                )
                pairs += len(rows)
                tokens += sum(len(r["prompt_ids"]) + len(r["chosen_ids"]) for r in rows)

        stats[split] = {
            "total_pairs": pairs,
            "total_docs": pairs,          # совместимость с extract_step_summary/build_data_flow
            "total_tokens": tokens,
            "dropped_too_long": dropped_long,
        }
        logger.info("[%s] пар: %d, токенов: %d, дропнуто по длине: %d",
                    split, pairs, tokens, dropped_long)

    return {"train": stats["train"], "val": stats["val"], "dtype": "int32"}