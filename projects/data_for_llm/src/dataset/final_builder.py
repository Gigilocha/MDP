import pyarrow.dataset as ds
from pathlib import Path
from typing import Generator
from transformers import PreTrainedTokenizerFast

from common.monitoring.logger import get_logger
from common.settings.paths import tokenized_source_split_dir
from .io.writers.bin_writer import BinWriter
from .io.shuffle_buffer import ShuffleBuffer
from .sampling.balancer import ProportionalSampler  


logger = get_logger(__name__)


def _read_tokenized_docs(path: Path, source_name: str, lang: str) -> Generator[dict, None, None]:
    if not path.exists():
        return
    dataset = ds.dataset(path, format="parquet")
    for batch in dataset.to_batches(batch_size=1000):
        for row in batch.to_pylist():
            yield {
                "id": row["id"],
                "tokens": row["tokens"],
                "source": source_name,
                "language": lang,
            }


def _chain_sources(base_dir: Path, lang: str, sources: list, split: str) -> Generator[dict, None, None]:
    """Объединяет все источники одного языка в один генератор."""
    for source in sources:
        path = tokenized_source_split_dir(base_dir, lang, source.name, split)
        yield from _read_tokenized_docs(path, source.name, lang)


def build_final_dataset(
    tokenizer: PreTrainedTokenizerFast,
    base_dir: Path,
    split: str,
    target_tokens: int,
    languages_cfg: dict,
    context_length: int,
    buffer_size: int = 500,  # <--- УМЕНЬШИЛИ ДО 500 (для перемешивания)
) -> tuple[int, dict]:
    
    out_dir = base_dir / "dataset" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = BinWriter(out_dir / "data.bin", out_dir / "index.parquet", dtype="int16")

    # 1. Бюджеты по языкам (в токенах)
    lang_budgets = {lang: int(target_tokens * cfg.share) for lang, cfg in languages_cfg.items()}
    
    # 2. Статистика по источникам (для манифеста)
    source_stats = {
        f"{lang}/{src.name}": {"tokens": 0, "docs": 0} 
        for lang, cfg in languages_cfg.items() 
        for src in cfg.sources
    }

    # 3. Создаем итераторы для каждого языка
    lang_iters = {}
    for lang, lang_cfg in languages_cfg.items():
        lang_iters[lang] = _chain_sources(base_dir, lang, lang_cfg.sources, split)

    # 4. Создаем балансировщик
    sampler = ProportionalSampler(lang_iters, lang_budgets)
    
    # 5. Создаем буфер для перемешивания
    buffer = ShuffleBuffer(max_size=buffer_size, seed=42)

    try:
        # 6. Основной цикл: берем документ из балансировщика
        while True:
            doc = sampler.get_next()
            if doc is None:
                break  # Все бюджеты исчерпаны

            # Оборачиваем в BOS/EOS
            tokens = [tokenizer.bos_token_id] + doc["tokens"] + [tokenizer.eos_token_id]
            
            # Кидаем в буфер (он перемешает)
            for buffered_doc in buffer.add({
                "id": doc["id"],
                "tokens": tokens,
                "source": doc["source"],
                "language": doc["language"],
            }):
                writer.add_document(
                    buffered_doc["id"],
                    buffered_doc["tokens"],
                    buffered_doc["source"],
                    buffered_doc["language"],
                )
                
                # Обновляем статистику (для манифеста)
                doc_lang = buffered_doc["language"]
                doc_src = buffered_doc["source"]
                src_key = f"{doc_lang}/{doc_src}"
                
                source_stats[src_key]["tokens"] += len(buffered_doc["tokens"])
                source_stats[src_key]["docs"] += 1

        # 7. Сбрасываем остатки буфера
        for buffered_doc in buffer.flush_all():
            writer.add_document(
                buffered_doc["id"],
                buffered_doc["tokens"],
                buffered_doc["source"],
                buffered_doc["language"],
            )
            
            doc_lang = buffered_doc["language"]
            doc_src = buffered_doc["source"]
            src_key = f"{doc_lang}/{doc_src}"
            
            source_stats[src_key]["tokens"] += len(buffered_doc["tokens"])
            source_stats[src_key]["docs"] += 1

    finally:
        writer.close()

    logger.info("[%s] Финальный датасет собран. Всего токенов: %d", split, writer.total_tokens)
    
    manifest = {
        "actual_tokens": writer.total_tokens,
        "distribution": source_stats,
    }
    return writer.total_tokens, manifest