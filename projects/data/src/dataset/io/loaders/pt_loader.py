from typing import Iterator
import hashlib
from itertools import chain
from pathlib import Path

from datasets import load_dataset

from common.monitoring.logger import get_logger
from dataset.document import Document
from dataset.io.loaders.filter import build_row_filter

logger = get_logger(__name__)

PROGRESS_EVERY = 10_000
STARVATION_WARN = 100      # предупредить: столько строк/файлов, ноль документов
STARVATION_LIMIT = 1000    # ошибка: столько строк/файлов, ноль документов


def make_id(source_name: str, text: str) -> str:
    """Стабильный id: первые 1000 символов + длина. Не зависит от порядка строк."""
    raw = f"{source_name}{text[:1000]}_{len(text)}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _check_schema(row: dict, source_cfg: dict, source_name: str) -> None:
    """Fail-fast: если text_field нет в первой строке — падаем сразу."""
    text_field = source_cfg.get("text_field", "text")
    if text_field not in row:
        raise ValueError(
            f"Источник {source_name}: в строках нет поля {text_field!r}. "
            f"Доступные колонки: {sorted(row.keys())}. "
            f"Проверь text_field в конфиге."
        )


def _starvation_error(source_name: str, rows: int, source_cfg: dict, row: dict) -> ValueError:
    return ValueError(
        f"Источник {source_name}: прочитано {rows} строк, отдано 0 документов.\n"
        f"  text_field: {source_cfg.get('text_field', 'text')!r}\n"
        f"  фильтры:    {source_cfg.get('filters')}\n"
        f"  колонки строки: {sorted(row.keys()) if isinstance(row, dict) else type(row).__name__}\n"
        f"Причина: несовпадение text_field или значений фильтра."
    )


def load_documents(
    lang_name: str,
    lang_cfg: dict,
    source_cfg: dict,
    token: str | None = None,
) -> Iterator[Document]:
    profile = lang_cfg["profile"]
    source_name = source_cfg["name"]
    kind = source_cfg.get("kind", "hf")
    text_field = source_cfg.get("text_field", "text")
    row_filter = build_row_filter(source_cfg)
    starvation_limit = int(source_cfg.get("starvation_limit", STARVATION_LIMIT))

    logger.info("Загрузка источника: %s (kind=%s, profile=%s)",
                source_name, kind, profile)

    # ---------- LOCAL ----------
    if kind == "local":
        path = Path(source_cfg["location"])
        if not path.exists():
            raise FileNotFoundError(f"Локальный файл не найден: {path}")
        ds = load_dataset("parquet", data_files=str(path), split="train", streaming=True)
        stream = iter(ds)
        first = next(stream, None)
        if first is None:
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
            text = row.get(text_field)
            if not text or not isinstance(text, str):
                continue
            yielded += 1
            yield Document(
                id=make_id(source_name, text),
                text=text,
                source=source_name,
                language=lang_name,
                profile=profile,
                parent_id=None,
            )
        if yielded == 0:
            raise _starvation_error(source_name, rows, source_cfg, first)
        logger.info("[%s] поток завершён: %d строк, %d документов",
                    source_name, rows, yielded)
        return

    # ---------- HF ----------
    if kind == "hf":
        kwargs = {
            "path": source_cfg["location"],
            "split": source_cfg["split"],
            "revision": source_cfg["revision"],
            "streaming": True,
        }
        if token:
            kwargs["token"] = token
        if source_cfg.get("subset"):
            kwargs["name"] = source_cfg["subset"]
        try:
            ds = load_dataset(**kwargs)
        except Exception as e:
            logger.error("Ошибка загрузки %s: %s", source_name, e)
            raise

        stream = iter(ds)
        first = next(stream, None)
        if first is None:
            raise ValueError(f"Источник {source_name} пуст (ни одной строки).")

        # ----- код (stack-v3 и подобные): строка = репозиторий со списком файлов -----
        if profile == "code":
            if "files" not in first:
                raise ValueError(
                    f"Источник {source_name}: profile=code, но в строках нет 'files'. "
                    f"Колонки: {sorted(first.keys())}."
                )
            code_filter = build_row_filter(
                source_cfg,
                default=[{"field": "language",
                          "value": source_cfg.get("language_filter", "python")}],
            )
            files_seen = 0
            yielded = 0
            for repo in chain((first,), stream):
                for f in repo.get("files", []):
                    files_seen += 1
                    if files_seen % PROGRESS_EVERY == 0:
                        logger.info("[%s] просмотрено %d файлов, отдано %d документов",
                                    source_name, files_seen, yielded)
                    if yielded == 0 and files_seen == STARVATION_WARN:
                        logger.warning("[%s] %d файлов, 0 документов — проверяю фильтр языка...",
                                       source_name, files_seen)
                    if yielded == 0 and files_seen >= starvation_limit:
                        raise ValueError(
                            f"Источник {source_name}: просмотрено {files_seen} файлов, "
                            f"отдано 0 документов.\n"
                            f"  filters/language_filter: {source_cfg.get('filters') or source_cfg.get('language_filter')}\n"
                            f"  ключи файла: {sorted(f.keys())}\n"
                            f"Причина: несовпадение метки языка файла."
                        )
                    if not code_filter(f):
                        continue
                    content = f.get("content") or ""
                    if not content or not isinstance(content, str):
                        continue
                    yielded += 1
                    yield Document(
                        id=make_id(source_name, content),
                        text=content,
                        source=source_name,
                        language=lang_name,
                        profile=profile,
                        parent_id=None,
                    )
            if yielded == 0:
                raise ValueError(
                    f"Источник {source_name}: поток кончился, отдано 0 документов "
                    f"(просмотрено {files_seen} файлов). Проверь фильтр языка."
                )
            logger.info("[%s] поток завершён: %d файлов, %d документов",
                        source_name, files_seen, yielded)
            return

        # ----- проза -----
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
            text = row.get(text_field)
            if not text or not isinstance(text, str):
                continue
            yielded += 1
            yield Document(
                id=make_id(source_name, text),
                text=text,
                source=source_name,
                language=lang_name,
                profile=profile,
                parent_id=None,
            )
        if yielded == 0:
            raise _starvation_error(source_name, rows, source_cfg, first)
        logger.info("[%s] поток завершён: %d строк, %d документов",
                    source_name, rows, yielded)
        return

    raise ValueError(f"Неизвестный тип источника: {kind}")