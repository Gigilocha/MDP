"""TRAIN: обучает ровно одну стадию за запуск."""
import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "src"), str(PROJECT.parent / "model")]

from common.monitoring.final_manifest import write_final_manifest
from common.monitoring.logger import setup_logger
from common.settings.paths import ALL_STAGES, Paths


def main() -> int:
    parser = argparse.ArgumentParser(description="MDP TRAIN")
    parser.add_argument("--stage", choices=ALL_STAGES, required=True)
    stage = parser.parse_args().stage
    paths = Paths(stage)
    logger = setup_logger("train", paths.work_dir() / "logs" / "train.log")
    info = {"project": "train", "stage": stage}
    try:
        from scripts.stages.run_stage import run_stage

        inputs, outputs, metrics = run_stage(paths, logger)
    except Exception as error:
        write_final_manifest(paths.manifest, status="failed", error=str(error), **info)
        raise
    write_final_manifest(paths.manifest, status="completed", inputs=inputs,
                         outputs=outputs, metrics=metrics, **info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
