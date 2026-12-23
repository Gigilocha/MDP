"""Тот же формат логов, что и в остальных проектах MDP."""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def init_logging(log_level: str | None = None, log_to_file: bool = True, run_id: str | None = None,
                 log_dir: Path | None = None, max_bytes: int = 10 * 1024 * 1024,
                 backup_count: int = 5) -> None:
    formatter = logging.Formatter(FMT, datefmt="%Y-%m-%d %H:%M:%S")
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_to_file and log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(Path(log_dir) / "data.log", maxBytes=max_bytes,
                                            backupCount=backup_count, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
    logging.basicConfig(level=log_level or "INFO", handlers=handlers, force=True)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
