from datetime import datetime, timezone
from pathlib import Path
import json
from common.settings.paths import cleaned_manifest_path, dropped_samples_dir


def build_cleaned_manifest(
    *,
    stage: str,
    run_id: str,
    cleaning_rules: dict,
    cleaning_params: dict,
    written_by_source: dict,        
    planned_by_lang: dict,
    shortfalls: list[dict],
    config_hash: str,               
    dedup_stats: dict | None = None,
    summary: dict | None = None,    
    timing: dict | None = None,     
) -> dict:
    """
    Создает манифест стадии очистки.
    
    :param written_by_source: Словарь вида {source: {train/val: {chars, docs, shards, bytes}}}
    :param summary: Словарь с общей статистикой {total_docs_processed, total_docs_written, 
                   total_docs_dropped, drop_reasons}
    :param timing: Словарь с временными метками {started_at, finished_at, duration_seconds}
    """
    manifest = {
        "stage": stage,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "config_hash": config_hash,
        "cleaning_rules": cleaning_rules,
        "cleaning_params": cleaning_params,
        "planned_chars_by_source": planned_by_lang,
        "written_by_source": written_by_source,   # Единая структура
        "shortfalls": shortfalls,
    }
    
    if dedup_stats:
        manifest["deduplication"] = dedup_stats
    
    if summary:
        manifest["summary"] = summary
    
    if timing:
        manifest["timing"] = timing
    
    return manifest

def write_dropped_samples(base: Path, cleaners: dict,
                          extra_samples: dict[str, list[str]] | None = None) -> None:
    for lang, cleaner in cleaners.items():
        for rule, stats in cleaner.stats.items():
            if not stats.samples:
                continue
            path = dropped_samples_dir(base, lang) / f"{rule}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                for text in stats.samples:
                    f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    for key, texts in (extra_samples or {}).items():
        if not texts:
            continue
        lang, rule = key.split("/", 1)
        path = dropped_samples_dir(base, lang) / f"{rule}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for text in texts:
                f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")