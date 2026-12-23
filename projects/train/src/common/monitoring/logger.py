# logger.py
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logger(name: str, log_file: Path, console_level=logging.INFO,
                 file_level=logging.DEBUG) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:            # защита от дублей при повторном вызове
        return logger
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    fmt = logging.Formatter(FMT, datefmt="%Y-%m-%d %H:%M:%S")

    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(log_file, maxBytes=50 * 1024**2,
                             backupCount=5, encoding="utf-8")
    fh.setLevel(file_level); fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(console_level); ch.setFormatter(fmt)

    logger.addHandler(fh); logger.addHandler(ch)
    return logger

def get_logger(name: str) -> logging.Logger:
    """
    Возвращает логгер для конкретного модуля.
    Используйте так: logger = get_logger(__name__)
    """
    return logging.getLogger(name)