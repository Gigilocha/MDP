import sys
from pathlib import Path

_SHARED_MODEL_SRC = Path(__file__).resolve().parents[2] / "model_core" / "src"
if str(_SHARED_MODEL_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_MODEL_SRC))

import argparse
from pathlib import Path

from common.settings import get_config
from common.monitoring.logger import setup_logger
from common.monitoring.idempotence import get_hash_from_dict, should_skip_stage, get_manifest_path

# Импорты стадий
from scripts.stages.run_pt import run_pt
from scripts.stages.run_sft import run_sft
# from scripts.stages.run_rlft import run_rlft


def main():
    parser = argparse.ArgumentParser(description="LLM Training Pipeline")
    parser.add_argument(
        "--stage",
        choices=["pt", "sft", "rlft", "all"],
        default="all",
        help="Какую стадию запускать"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Перезапустить обучение, даже если манифест уже есть"
    )
    args = parser.parse_args()

    config = get_config(args.stage)
    env = config.env

    # Настройка логгера
    log_file = env.logs_dir / "train_pipeline.log"
    logger = setup_logger("train_pipeline", log_file)

    # Считаем хеш конфига
    config_hash = get_hash_from_dict(config.model_dump())
    logger.info(f"Config hash: {config_hash}")
    logger.info(f"Starting stage: {args.stage}")

    # Проверка идемпотентности
    def should_run(stage: str) -> bool:
        if args.force:
            return True
        manifest_path = get_manifest_path(stage, env.manifests_dir)
        if should_skip_stage(manifest_path, config_hash):
            logger.info(f"--- СТАДИЯ {stage.upper()}: УЖЕ ОБУЧЕНА (ПРОПУЩЕНА) ---")
            return False
        return True

    # Запуск стадий
    if args.stage in ["pt", "all"] and should_run("pt"):
        logger.info("=== ЗАПУСК PRE-TRAINING ===")
        run_pt(config, config_hash, logger)

    if args.stage in ["sft", "all"] and should_run("sft"):
        logger.info("=== ЗАПУСК SFT ===")
        run_sft(config, config_hash, logger)

    if args.stage in ["rlft", "all"] and should_run("rlft"):
        logger.info("=== ЗАПУСК RLFT ===")
        # run_rlft(config, config_hash, logger)
        logger.warning("RLFT еще не реализован")

    logger.info("Pipeline completed!")


if __name__ == "__main__":
    main()