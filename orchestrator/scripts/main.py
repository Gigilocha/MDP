import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orchestrator.logger import setup_logger
from orchestrator.paths import Paths
from orchestrator.runner import STAGES, run


def main() -> int:
    parser = argparse.ArgumentParser(description="MDP orchestrator")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run", type=int, help="продолжить этот запуск; без флага создаётся новый")
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()

    paths = Paths(args.experiment)
    if not paths.config.exists():
        parser.error(f"нет конфига {paths.config}")
    resume = args.run is not None
    if resume and not paths.run_dir(args.run).exists():
        parser.error(f"нет запуска {paths.run_dir(args.run)}")
    number = args.run if resume else paths.next_run()

    logger = setup_logger("orchestrator", paths.run_dir(number) / "orchestrator.log")
    ok = run(paths, number, logger, resume=resume, only_stage=args.stage)
    logger.info("Запуск %03d: %s", number, "готово" if ok else "остановлен с ошибкой")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
