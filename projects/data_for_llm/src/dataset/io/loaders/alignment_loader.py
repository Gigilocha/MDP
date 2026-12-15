from typing import Iterator
import json
from itertools import chain
from pathlib import Path

from datasets import load_dataset

from common.monitoring.logger import get_logger
from dataset.document import DPODocument, Message
from dataset.io.loaders.filter import build_row_filter
from dataset.io.loaders.pt_loader import make_id

logger = get_logger(__name__)

PROGRESS_EVERY = 10_000
STARVATION_WARN = 100
STARVATION_LIMIT = 1000

ROLE_MAP = {
    "user": "user", "human": "user",
    "assistant": "assistant", "gpt": "assistant", "bot": "assistant",
    "system": "system",
}


def _required_fields(source_cfg: dict) -> list[str]:
    fmt = source_cfg.get("format", "fields")
    if fmt == "fields":
        return [
            source_cfg.get("prompt_field", "prompt"),
            source_cfg.get("chosen_field", "chosen"),
            source_cfg.get("rejected_field", "rejected"),
        ]
    return [
        source_cfg.get("chosen_field", "chosen"),
        source_cfg.get("rejected_field", "rejected"),
    ]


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
        f"Источник {source_name}: прочитано {rows} строк, отдано 0 пар.\n"
        f"  format:  {source_cfg.get('format', 'fields')}\n"
        f"  поля:    {_required_fields(source_cfg)}\n"
        f"  фильтры: {source_cfg.get('filters')}\n"
        f"  колонки строки: {sorted(row.keys()) if isinstance(row, dict) else type(row).__name__}\n"
        f"Причина: несовпадение format/имён полей/значений фильтра."
    )


def _norm_messages(raw, role_field: str, content_field: str) -> list[Message]:
    out = []
    for m in raw or []:
        if not isinstance(m, dict):
            continue
        role = ROLE_MAP.get(m.get(role_field))
        content = (m.get(content_field) or "").strip()
        if role and content:
            out.append(Message(role, content))
    return out


def _row_to_parts(row: dict, source_cfg: dict):
    """Сырая строка -> (prompt: list[Message], chosen: str, rejected: str) или None."""
    fmt = source_cfg.get("format", "fields")

    if fmt == "fields":
        prompt = (row.get(source_cfg.get("prompt_field", "prompt")) or "").strip()
        chosen = (row.get(source_cfg.get("chosen_field", "chosen")) or "").strip()
        rejected = (row.get(source_cfg.get("rejected_field", "rejected")) or "").strip()
        if not prompt or not chosen or not rejected or chosen == rejected:
            return None
        msgs = []
        sys_field = source_cfg.get("system_field")
        if sys_field:
            sys_text = (row.get(sys_field) or "").strip()
            if sys_text:
                msgs.append(Message("system", sys_text))
        msgs.append(Message("user", prompt))
        return msgs, chosen, rejected

    # format=messages: chosen/rejected — целые диалоги
    role_field = source_cfg.get("role_field", "role")
    content_field = source_cfg.get("content_field", "content")
    chosen_msgs = _norm_messages(row.get(source_cfg.get("chosen_field", "chosen")),
                                 role_field, content_field)
    rejected_msgs = _norm_messages(row.get(source_cfg.get("rejected_field", "rejected")),
                                   role_field, content_field)
    if not chosen_msgs or not rejected_msgs:
        return None
    if chosen_msgs[-1].role != "assistant" or rejected_msgs[-1].role != "assistant":
        return None
    chosen = chosen_msgs[-1].content
    rejected = rejected_msgs[-1].content
    if chosen == rejected:
        return None
    prompt_raw = row.get(source_cfg.get("prompt_field", "prompt"))
    if isinstance(prompt_raw, str) and prompt_raw.strip():
        prompt = [Message("user", prompt_raw.strip())]
    else:
        prompt = chosen_msgs[:-1]
    if not prompt:
        return None
    return prompt, chosen, rejected


def load_alignment_documents(
    source_cfg: dict,
    lang_name: str,
    token: str | None = None,
) -> Iterator[DPODocument]:
    source_name = source_cfg["name"]
    kind = source_cfg.get("kind", "hf")
    row_filter = build_row_filter(source_cfg)
    starvation_limit = int(source_cfg.get("starvation_limit", STARVATION_LIMIT))

    logger.info("Загрузка alignment источника: %s (format=%s)",
                source_name, source_cfg.get("format", "fields"))

    def _emit(parts) -> DPODocument:
        prompt, chosen, rejected = parts
        seed = "\n".join(m.content for m in prompt) + "\n" + chosen
        return DPODocument(
            id=make_id(source_name, seed),
            prompt=prompt,
            chosen=chosen,
            rejected=rejected,
            source=source_name,
            language=lang_name,
            profile="alignment",
            parent_id=None,
        )

    if kind == "local":
        path = Path(source_cfg["location"])
        if not path.exists():
            raise FileNotFoundError(f"Alignment файл не найден: {path}")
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
                parts = _row_to_parts(row, source_cfg)
                if not parts:
                    continue
                yielded += 1
                yield _emit(parts)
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
                logger.info("[%s] прочитано %d строк, отдано %d пар",
                            source_name, rows, yielded)
            if yielded == 0 and rows == STARVATION_WARN:
                logger.warning("[%s] %d строк, 0 пар — проверяю схему/фильтры...",
                               source_name, rows)
            if yielded == 0 and rows >= starvation_limit:
                raise _starvation_error(source_name, rows, source_cfg, row)
            if not row_filter(row):
                continue
            parts = _row_to_parts(row, source_cfg)
            if not parts:
                continue
            yielded += 1
            yield _emit(parts)
        if yielded == 0:
            raise _starvation_error(source_name, rows, source_cfg, first)
        logger.info("[%s] поток завершён: %d строк, %d пар",
                    source_name, rows, yielded)
        return

    raise ValueError(f"Неизвестный тип источника: {kind}")