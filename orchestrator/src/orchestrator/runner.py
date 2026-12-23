"""Жизненный цикл запуска: стадии -> проекты -> проверка итоговых манифестов."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import yaml

from .paths import Paths

STAGES = ("pt", "mid", "sft", "align", "rlvr")
PROJECTS = ("data", "model", "train", "eval")


def config_hash(paths: Paths, project: str) -> str:
    digest = hashlib.sha256()
    for file in sorted((paths.project_configs / project).rglob("*.yaml")):
        digest.update(file.relative_to(paths.project_configs).as_posix().encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def read_manifest(path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_done(manifest: dict | None, project: str, stage: str, expected_hash: str) -> bool:
    return bool(
        manifest
        and manifest.get("status") == "completed"
        and manifest.get("project") == project
        and manifest.get("stage") == stage
        and manifest.get("config_hash") == expected_hash
        and all(os.path.exists(p) for p in manifest.get("outputs", {}).values())
    )


def prepare_dump(paths: Paths, run_name: str, resume: bool) -> None:
    """Новый запуск начинает с пустого dump; продолжить можно только свой."""
    owner = paths.dump / ".owner"
    key = f"{paths.experiment.name}/{run_name}"
    if resume:
        if not owner.exists() or owner.read_text(encoding="utf-8") != key:
            raise RuntimeError(f"В dump лежат данные другого запуска, продолжить {key} нельзя")
        return
    shutil.rmtree(paths.dump, ignore_errors=True)
    paths.dump.mkdir(parents=True)
    owner.write_text(key, encoding="utf-8")


def run(paths: Paths, number: int, logger, resume: bool = False, only_stage: str | None = None) -> bool:
    stages = yaml.safe_load(paths.config.read_text(encoding="utf-8"))["stages"]
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"Неизвестные стадии в {paths.config}: {unknown}")

    run_dir = paths.run_dir(number)
    prepare_dump(paths, run_dir.name, resume)
    run_dir.mkdir(parents=True, exist_ok=True)

    previous, dirty = None, False
    for stage in stages:
        if only_stage and stage != only_stage:
            previous = stage
            continue
        for project in PROJECTS:
            expected = config_hash(paths, project)
            manifest_path = run_dir / "manifests" / stage / f"{project}.json"
            # после перезапуска любого шага все следующие тоже перезапускаются
            if not dirty and is_done(read_manifest(manifest_path), project, stage, expected):
                logger.info("%s/%s: уже выполнен, пропуск", stage, project)
                continue
            dirty = True
            manifest_path.unlink(missing_ok=True)

            env = os.environ | {
                "MDP_CONFIG_DIR": str(paths.project_configs),
                "MDP_RUN_DIR": str(run_dir),
                "MDP_DUMP_DIR": str(paths.dump),
                "MDP_CACHE_DIR": str(paths.cache),
                "MDP_CONFIG_HASH": expected,
                "MDP_PREV_STAGE": previous or "",
                "PYTHONUTF8": "1",
            }
            project_dir = paths.projects / project
            logger.info("%s/%s: запуск", stage, project)
            code = subprocess.run(
                [sys.executable, str(project_dir / "scripts" / "pipeline.py"), "--stage", stage],
                cwd=project_dir, env=env,
            ).returncode
            manifest = read_manifest(manifest_path)
            if code != 0 or not is_done(manifest, project, stage, expected):
                error = (manifest or {}).get("error") or "нет корректного итогового манифеста"
                logger.error("%s/%s: ошибка (код %d): %s", stage, project, code, error)
                return False
        previous = stage
    return True
