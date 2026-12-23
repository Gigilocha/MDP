import re
import logging
import os
from pathlib import Path
from logging.handlers import RotatingFileHandler
from common.settings.paths import PROJECT_ROOT

# Глобальный флаг, чтобы инициализировать логгер только один раз
_is_initialized = False

class ColoredFormatter(logging.Formatter):
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
    }
    BOLD = '\033[1m'
    RESET = '\033[0m'

    def format(self, record: logging.LogRecord) -> str:
        # Делаем копию записи, чтобы цвета не попали в файловый лог
        record_copy = logging.makeLogRecord(record.__dict__)
        levelname = record_copy.levelname
        
        if levelname in self.COLORS:
            record_copy.levelname = f"{self.COLORS[levelname]}{self.BOLD}{levelname}{self.RESET}"

        message = super().format(record_copy)

        # Подсветка метрик пайплайна (добавил tokens, chars, KB, s)
        if levelname == "INFO":
            # Подсвечиваем числа с единицами измерения
            message = re.sub(
                r'(\d[\d.,]*\s*(?:GB|MB|KB|chars|tokens|docs|s|ms|%))', 
                rf'{self.BOLD}\1{self.RESET}', 
                message, 
                flags=re.IGNORECASE
            )
            # Подсвечиваем "Shard X"
            message = re.sub(
                r'(Shard \d+)', 
                rf'{self.COLORS["INFO"]}{self.BOLD}\1{self.RESET}', 
                message, 
                flags=re.IGNORECASE
            )
        
        return message


def init_logging(
    log_level: str | None = None,
    log_to_file: bool = True,
    run_id: str | None = None,
    log_dir: Path | None = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 5
) -> None:
    """
    Инициализирует корневой логгер приложения. 
    Должна вызываться ОДИН РАЗ в точке входа (например, в pipeline.py).
    """
    global _is_initialized
    if _is_initialized:
        return

    # Трюк для включения поддержки ANSI-цветов в консоли Windows
    if os.name == 'nt':
        os.system('')

    level_str = (log_level or os.getenv("LOG_LEVEL", "INFO")).upper()
    level = getattr(logging, level_str, logging.INFO)

    # Настраиваем корневой логгер
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Очищаем старые хендлеры, если вдруг были
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # 1. Консольный хендлер (с цветами)
    console_handler = logging.StreamHandler()
    console_formatter = ColoredFormatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s', 
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # 2. Файловый хендлер (без цветов, с ротацией)
    if log_to_file:
        base_log_name = f"pipeline_{run_id}.log" if run_id else "app.log"
        if log_dir is not None:
            log_path = Path(log_dir) / base_log_name
        else:
            log_file_str = os.getenv("LOG_FILE_PATH", f"output/logs/{base_log_name}")
            log_path = Path(log_file_str)
            if not log_path.is_absolute():
                log_path = PROJECT_ROOT / log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        # Обычный форматтер, но добавляем %(filename)s:%(lineno)d для отладки в файле
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)

    _is_initialized = True


def get_logger(name: str) -> logging.Logger:
    """
    Возвращает логгер для конкретного модуля.
    Используйте так: logger = get_logger(__name__)
    """
    return logging.getLogger(name)