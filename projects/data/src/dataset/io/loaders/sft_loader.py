from typing import Iterator
import json
from itertools import chain
from pathlib import Path

from datasets import load_dataset

from common.monitoring.logger import get_logger
from dataset.document import Document
from dataset.io.loaders.filter import build_row_filter
from dataset.io.loaders.pt_loader import make_id

logger = get_logger(__name__)

PROGRESS_EVERY = 10_000
STARVATION_WARN = 100      # предупредить: столько строк, ноль документов
STARVATION_LIMIT = 1000    # ошибка: столько строк, ноль документов

ROLE_MAP = {
    "user": "user", "human": "user",
    "assistant": "assistant", "gpt": "assistant", "bot": "assistant",
}


def _make_sft_text(instruction: str, response: str) -> str:
    return (
        f"<|user_start|>\n{instruction}\n"
        f"<|assistant_start|>\n{response}\n<|assistant_end|>"
    )


def _render_messages(turns: list[tuple[str, str]]) -> str | None:
    if not turns or turns[-1][0] != "assistant":
        return None
    if not any(role == "user" for role, _ in turns):
        return None
    parts = []
    for role, content in turns:
        if role == "user":
            parts.append(f"<|user_start|>\n{content}")
        elif role == "assistant":
            parts.append(f"<|assistant_start|>\n{content}\n<|assistant_end|>")
    return "\n".join(parts)


def _required_fields(source_cfg: dict) -> list[str]:
    fmt = source_cfg.get("format", "fields")
    if fmt == "fields":
        return [
            source_cfg.get("instruction_field", "instruction"),
            source_cfg.get("response_field", "output"),
        ]
    return [source_cfg.get("messages_field", "messages")]


def _check_schema(row: dict, source_cfg: dict, source_name: str) -> None:
    missing = [f for f in _required_fields(source_cfg) if f not in row]
    if missing:
        raise ValueError(
            f"Источник {source_name}: в строках нет полей {missing} "
            f"(format={source_cfg.get('format', 'fields')}). "
            f"Доступные колонки: {sorted(row.keys())}."
        )


def _starvation_error(source_name: str, rows: int, source_cfg: dict, row: dict) -> ValueError:
    return ValueError(
        f"Источник {source_name}: прочитано {rows} строк, отдано 0 документов.\n"
        f"  format:  {source_cfg.get('format', 'fields')}\n"
        f"  поля:    {_required_fields(source_cfg)}\n"
        f"  фильтры: {source_cfg.get('filters')}\n"
        f"  колонки строки: {sorted(row.keys())}\n"
        f"Причина: несовпадение format/имён полей/значений фильтра."
    )


def _row_to_text(row: dict, source_cfg: dict) -> str | None:
    fmt = source_cfg.get("format", "fields")
    if fmt == "fields":
        instr = (row.get(source_cfg.get("instruction_field", "instruction")) or "").strip()
        resp = (row.get(source_cfg.get("response_field", "output")) or "").strip()
        if not instr or not resp:
            return None
        return _make_sft_text(instr, resp)

    raw = row.get(source_cfg.get("messages_field", "messages")) or []
    role_field = source_cfg.get("role_field", "role")
    content_field = source_cfg.get("content_field", "content")
    turns = []
    for m in raw:
        if not isinstance(m, dict):
            continue
        role = ROLE_MAP.get(m.get(role_field))
        content = (m.get(content_field) or "").strip()
        if role in ("user", "assistant") and content:
            turns.append((role, content))
    return _render_messages(turns)


def load_sft_documents(
    source_cfg: dict,
    lang_name: str,
    token: str | None = None,
) -> Iterator[Document]:
    source_name = source_cfg["name"]
    kind = source_cfg.get("kind", "hf")
    row_filter = build_row_filter(source_cfg)
    starvation_limit = int(source_cfg.get("starvation_limit", STARVATION_LIMIT))

    logger.info("Загрузка SFT источника: %s (format=%s)",
                source_name, source_cfg.get("format", "fields"))

    if kind == "local":
        path = Path(source_cfg["location"])
        if not path.exists():
            raise FileNotFoundError(f"SFT файл не найден: {path}")
        rows = 0
        yielded = 0
        first_row = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows += 1
                if first_row is None:
                    first_row = row
                    _check_schema(row, source_cfg, source_name)
                if yielded == 0 and rows >= starvation_limit:
                    raise _starvation_error(source_name, rows, source_cfg, row)
                if not row_filter(row):
                    continue
                text = _row_to_text(row, source_cfg)
                if not text:
                    continue
                yielded += 1
                yield Document(
                    id=make_id(source_name, text),
                    text=text,
                    source=source_name,
                    language=lang_name,
                    profile="sft",
                    parent_id=None,
                )
        if yielded == 0 and rows > 0:
            raise _starvation_error(source_name, rows, source_cfg, first_row or {})
        return

    if kind == "hf":
        kwargs = {
            "path": source_cfg["location"],
            "streaming": True,
            "revision": source_cfg["revision"],
        }
        if source_cfg.get("split"):
            kwargs["split"] = source_cfg["split"]
        if source_cfg.get("subset"):
            kwargs["name"] = source_cfg["subset"]
        if token:
            kwargs["token"] = token
        ds = load_dataset(**kwargs)

        stream = iter(ds)
        try:
            first = next(stream)
        except StopIteration:
            raise ValueError(f"Источник {source_name} пуст (ни одной строки).")
        _check_schema(first, source_cfg, source_name)

        rows = 0
        yielded = 0
        for row in chain((first,), stream):
            rows += 1
            if rows % PROGRESS_EVERY == 0:
                logger.info("[%s] прочитано %d строк, отдано %d документов",
                            source_name, rows, yielded)
            if yielded == 0 and rows == STARVATION_WARN:
                logger.warning("[%s] %d строк, 0 документов — проверяю схему/фильтры...",
                               source_name, rows)
            if yielded == 0 and rows >= starvation_limit:
                raise _starvation_error(source_name, rows, source_cfg, row)
            if not row_filter(row):
                continue
            text = _row_to_text(row, source_cfg)
            if not text:
                continue
            yielded += 1
            yield Document(
                id=make_id(source_name, text),
                text=text,
                source=source_name,
                language=lang_name,
                profile="sft",
                parent_id=None,
            )
        if yielded == 0:
            raise _starvation_error(source_name, rows, source_cfg, first)
        logger.info("[%s] поток завершён: %d строк, %d документов",
                    source_name, rows, yielded)
        return

    raise ValueError(f"Неизвестный тип источника: {kind}")