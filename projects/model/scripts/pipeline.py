"""MODEL: проверяет конфиг и собирает модель. Обучением не занимается."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from model_core import ModelConfig, build_model
from model_core.final_manifest import write_final_manifest
from model_core.paths import ALL_STAGES, Paths


def main() -> int:
    parser = argparse.ArgumentParser(description="MDP MODEL")
    parser.add_argument("--stage", choices=ALL_STAGES, required=True)
    stage = parser.parse_args().stage
    paths = Paths(stage)
    config_path = paths.config_dir / "model.yaml"
    output = paths.work_dir() / "config.json"
    info = {"project": "model", "stage": stage, "inputs": {"config": config_path}}
    try:
        cfg = ModelConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
        params = sum(p.numel() for p in build_model(cfg).parameters())
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")
    except Exception as error:
        write_final_manifest(paths.manifest, status="failed", error=str(error), **info)
        raise
    write_final_manifest(paths.manifest, status="completed", outputs={"model_config": output},
                         metrics={"parameters": params}, **info)
    print(f"MODEL: {params / 1e6:.2f}M параметров -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
