from dataclasses import replace
from typing import Iterable
import zlib

from dataset.document import Document, DPODocument, Message
from dataset.cleaning.cleaner import Cleaner
from dataset.io.writers.writer import Writer
from dataset.cleaning.dedup.fuzzy import FuzzyDeduplicator
from dataset.cleaning.dedup.exact import ExactDeduplicator


def _collect(samples: dict | None, key: str, text: str, cap: int = 20) -> None:
    if samples is None:
        return
    lst = samples.setdefault(key, [])
    if len(lst) < cap:
        lst.append(text[:300])

def sample_source(
    docs: Iterable[Document],
    cleaner: Cleaner,
    budget_chars: int,
    train_writer: Writer,
    val_writer: Writer,
    val_split_ratio: float,
    split_salt: str,
    exact_dedup: ExactDeduplicator | None = None,
    fuzzy_dedup: FuzzyDeduplicator | None = None,
    dedup_samples: dict | None = None
) -> dict[str, dict[str, int]]:
    train_chars = 0
    train_docs = 0
    val_chars = 0
    val_docs = 0
    MIN_REMAINING = max(1000, budget_chars // 1000)
    MAX_MISSES = 500
    misses = 0

    for doc in docs:
        remaining = budget_chars - (train_chars + val_chars)
        if remaining < MIN_REMAINING:
            break
        text = cleaner.clean(doc.text)
        if text is None:
            continue
        if exact_dedup is not None and exact_dedup.is_duplicate(text):
            _collect(dedup_samples, f"{doc.language}/exact_dedup", text)
            continue
        if fuzzy_dedup is not None and fuzzy_dedup.is_duplicate(text):
            _collect(dedup_samples, f"{doc.language}/fuzzy_dedup", text)
            continue
        if len(text) > remaining:
            misses += 1
            if misses >= MAX_MISSES:
                break
            continue
        misses = 0
        bucket = zlib.crc32(f"{split_salt}{doc.id}".encode("utf-8")) % 100
        final = replace(doc, text=text)
        if bucket < val_split_ratio * 100:
            val_writer.add(final)
            val_chars += len(text)
            val_docs += 1
        else:
            train_writer.add(final)
            train_chars += len(text)
            train_docs += 1

    return {
        "train": {"chars": train_chars, "docs": train_docs},
        "val":   {"chars": val_chars,   "docs": val_docs},
    }


def sample_dpo_source(
    docs: Iterable[DPODocument],
    cleaner: Cleaner,
    budget_chars: int,
    train_writer: Writer,
    val_writer: Writer,
    val_split_ratio: float,
    split_salt: str,
    exact_dedup: ExactDeduplicator | None = None,
    fuzzy_dedup: FuzzyDeduplicator | None = None,
    dedup_samples: dict | None = None,
) -> dict[str, dict[str, int]]:
    train_chars = train_docs = val_chars = val_docs = 0
    MIN_REMAINING = max(1000, budget_chars // 1000)
    MAX_MISSES = 500
    misses = 0

    for doc in docs:
        remaining = budget_chars - (train_chars + val_chars)
        if remaining < MIN_REMAINING:
            break

        # Очистка по частям: промпт по сообщениям + оба ответа
        cleaned_prompt = []
        dropped = False
        for m in doc.prompt:
            cc = cleaner.clean(m.content)
            if cc is None:
                dropped = True
                break
            cleaned_prompt.append(Message(m.role, cc))
        if dropped or not cleaned_prompt:
            continue
        c_chosen = cleaner.clean(doc.chosen)
        if c_chosen is None:
            continue
        c_rejected = cleaner.clean(doc.rejected)
        if c_rejected is None or c_rejected == c_chosen:
            continue

        # Дедуп по промпту
        dedup_key = "\n".join(m.content for m in cleaned_prompt)
        if exact_dedup is not None and exact_dedup.is_duplicate(dedup_key):
            _collect(dedup_samples, f"{doc.language}/exact_dedup", dedup_key)
            continue
        if fuzzy_dedup is not None and fuzzy_dedup.is_duplicate(dedup_key):
            _collect(dedup_samples, f"{doc.language}/fuzzy_dedup", dedup_key)
            continue

        size = len(dedup_key) + len(c_chosen) + len(c_rejected)
        if size > remaining:
            misses += 1
            if misses >= MAX_MISSES:
                break
            continue
        misses = 0

        bucket = zlib.crc32(f"{split_salt}{doc.id}".encode("utf-8")) % 100
        final = replace(doc, prompt=cleaned_prompt, chosen=c_chosen, rejected=c_rejected)
        if bucket < val_split_ratio * 100:
            val_writer.add(final)
            val_chars += size
            val_docs += 1
        else:
            train_writer.add(final)
            train_chars += size
            train_docs += 1

    return {
        "train": {"chars": train_chars, "docs": train_docs},
        "val":   {"chars": val_chars,   "docs": val_docs},
    }