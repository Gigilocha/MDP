from datetime import datetime, timezone
from pathlib import Path
import json

from common.settings.paths import STEP_MANIFESTS, step_manifest_relpath
from common.monitoring.manifests.dataset_manifest import normalize_sources


def load_step_manifest(base_dir: Path, step: str) -> dict | None:
    parts = STEP_MANIFESTS.get(step)
    if not parts:
        return None
    path = base_dir.joinpath(*parts)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def build_pipeline_manifest(*, pipeline_id: str, stage: str, config_hash: str,
                            steps: dict, data_flow: dict, metadata: dict | None = None) -> dict:
    manifest = {
        "pipeline_id": pipeline_id,
        "stage": stage,                       # pt / sft / alignment
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "steps": steps,                       
        "data_flow": data_flow,
    }
    if metadata:
        manifest["metadata"] = metadata
    return manifest


def extract_step_summary(manifest: dict, step: str) -> dict:
    timing = manifest.get("timing") or {}
    base = {
        "status": "completed",
        "manifest_path": step_manifest_relpath(step),
        "duration_seconds": timing.get("duration_seconds", 0),
    }
    if step == "cleaning":
        summary = manifest.get("summary") or {}
        base["summary"] = {
            "total_docs_processed": summary.get("total_docs_processed", 0),
            "total_docs_written": summary.get("total_docs_written", 0),
            "total_docs_dropped": summary.get("total_docs_dropped", 0),
        }
        base["sources_skipped"] = summary.get("sources_skipped", [])
    elif step == "tokenizer":
        base["vocab_size"] = manifest.get("vocab_size_actual", 0)
        base["sample_chars"] = manifest.get("sample_chars_actual", 0)
    elif step == "tokenization":
        train, val = manifest.get("train") or {}, manifest.get("val") or {}
        base["total_tokens"] = train.get("total_tokens", 0) + val.get("total_tokens", 0)
        base["total_docs"] = train.get("total_docs", 0) + val.get("total_docs", 0)
    elif step == "dataset":
        train, val = manifest.get("train") or {}, manifest.get("val") or {}
        base["train_tokens"] = train.get("actual_tokens", 0)
        base["val_tokens"] = val.get("actual_tokens", 0)
    else:
        base["status"] = "unknown"
    return base


def _split_chars(source_data: dict) -> int:
    """Сумма chars по сплитам источника, с защитой от не-словарей."""
    if not isinstance(source_data, dict):
        return 0
    return sum(s.get("chars", 0) for s in source_data.values() if isinstance(s, dict))


def _with_pct(sources: dict | None, total: int) -> dict:
    """Плоские источники + доля в процентах."""
    result = {}
    for key, data in normalize_sources(sources).items():
        tokens = data.get("tokens", 0)
        result[key] = {**data, "pct": round(tokens / total * 100, 2) if total else 0.0}
    return result

def build_data_flow(
    cleaning_manifest: dict | None,
    tokenizer_manifest: dict | None,
    tokenized_manifest: dict | None,
    dataset_manifest: dict | None,
) -> dict:
    """Поток данных: сырые источники → очистка → токенизация → финальный датасет."""
    data_flow: dict = {}

    # 1. Источники → очищенные символы
    if cleaning_manifest:
        planned = cleaning_manifest.get("planned_chars_by_source") or {}
        written = (
            cleaning_manifest.get("written_by_source")
            or cleaning_manifest.get("written_chars")
            or {}
        )
        raw_sources = {}
        for source_key, planned_chars in planned.items():
            cleaned_chars = _split_chars(written.get(source_key, {}))
            raw_sources[source_key] = {
                "planned_chars": planned_chars,
                "cleaned_chars": cleaned_chars,
                "completion_pct": round(cleaned_chars / planned_chars * 100, 2) if planned_chars else 0.0,
            }
        data_flow["raw_sources"] = raw_sources

    # 2. Токенизация
    if tokenized_manifest:
        train = tokenized_manifest.get("train") or {}
        val = tokenized_manifest.get("val") or {}
        total_tokens = train.get("total_tokens", 0) + val.get("total_tokens", 0)
        total_docs = train.get("total_docs", 0) + val.get("total_docs", 0)
        tokenizer_info = tokenized_manifest.get("tokenizer") or {}
        vocab = (
            (tokenizer_manifest or {}).get("vocab_size_actual")
            or tokenized_manifest.get("tokenizer_vocab_size", 0)
        )
        data_flow["tokenization"] = {
            "tokenizer_path": tokenizer_info.get("path", ""),
            "vocab_size": vocab,
            "total_tokens": total_tokens,
            "avg_tokens_per_doc": round(total_tokens / total_docs, 1) if total_docs else 0,
        }

    # 3. Финальный датасет
    if dataset_manifest:
        target_tokens = dataset_manifest.get("target_tokens", 0)
        train = dataset_manifest.get("train") or {}
        val = dataset_manifest.get("val") or {}
        train_actual = train.get("actual_tokens", 0)
        val_actual = val.get("actual_tokens", 0)
        train_target = train.get("target_tokens", 0)
        val_target = val.get("target_tokens", 0)
        output_files = dataset_manifest.get("output_files") or {}
        bin_bytes = output_files.get("data_bin_size_bytes", 0)
        data_flow["final_dataset"] = {
            "target_tokens": target_tokens,
            "train": {
                "actual_tokens": train_actual,
                "target_tokens": train_target,
                "completion_pct": round(train_actual / train_target * 100, 2) if train_target else None,
                "sources": _with_pct(train.get("sources"), train_actual),
            },
            "val": {
                "actual_tokens": val_actual,
                "target_tokens": val_target,
                "completion_pct": round(val_actual / val_target * 100, 2) if val_target else None,
                "sources": _with_pct(val.get("sources"), val_actual),
            },
            "output_files": {
                "data_bin_size_bytes": bin_bytes,
                "index_parquet_size_bytes": output_files.get("index_parquet_size_bytes", 0),
                "data_bin_size_mb": round(bin_bytes / (1024 * 1024), 1),
                "splits": output_files.get("splits", {}),
            },
        }
    return data_flow