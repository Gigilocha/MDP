import argparse
from pathlib import Path
from typing import Optional

STAGES = ("pt", "mid", "sft", "align", "rlvr")                          # стадии обучения
STEPS = ("cleaning", "tokenizer", "tokenization", "dataset") # шаги пайплайна


def create_base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--logs-dir", type=Path, default=None)          
    parser.add_argument("--manifests-dir", type=Path, default=None)     
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def add_stage_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--stage", choices=STAGES, default="pt",
                        help="Стадия обучения: pt / sft / alignment")
    return parser


def create_stage_parser(description: str) -> argparse.ArgumentParser:
    """Парсер для одиночного запуска стадии (python scripts/stages/build_cleaned.py --stage sft)."""
    return add_stage_arg(create_base_parser(description))


def parse_stage_argv(description: str = "") -> tuple[str, argparse.Namespace]:
    args = create_stage_parser(description).parse_args()
    return args.stage, args


def create_pipeline_parser() -> argparse.ArgumentParser:
    parser = create_base_parser("LLM Data Pipeline - подготовка данных для обучения")
    add_stage_arg(parser)
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=None,
                        help="Шаги для запуска (по умолчанию все). Было --stages.")
    parser.add_argument("--force", action="store_true",
                        help="Игнорировать идемпотентность")
    parser.add_argument("--dry-run", action="store_true",
                        help="Показать план, не запуская")
    parser.add_argument("--list-stages", action="store_true",
                        help="Показать статус шагов для стадии и выйти")
    return parser


def apply_env_overrides(args: argparse.Namespace) -> None:
    """--config-dir/--output-dir/--logs-dir/--manifests-dir поверх .env."""
    if args.config_dir or args.output_dir or args.logs_dir or args.manifests_dir:
        from common.settings import get_config, get_env_settings  # Импорт без src.
        env = get_env_settings()
        if args.config_dir:
            env.configs_dir = Path(args.config_dir)
        if args.output_dir:
            env.output_dir = Path(args.output_dir)
        if args.logs_dir:
            env.logs_dir = Path(args.logs_dir)
        if args.manifests_dir:
            env.manifests_dir = Path(args.manifests_dir)
        get_config.cache_clear()


def validate_paths(config_dir: Optional[Path], output_dir: Optional[Path]) -> None:
    if config_dir and not config_dir.exists():
        raise FileNotFoundError(f"Config directory not found: {config_dir}")
    if config_dir and not config_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {config_dir}")
    if output_dir and output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {output_dir}")