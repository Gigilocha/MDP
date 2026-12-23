import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "src")]

from common.settings.paths import ALL_STAGES, Paths

# Пути выставляются до остальных импортов: HF_HOME читается при импорте datasets
_STAGE_ARG = next((sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--stage"), "pt")
if _STAGE_ARG in ALL_STAGES:
    Paths(_STAGE_ARG).export_env()

from common.monitoring.final_manifest import write_final_manifest

from common.settings.cli import (
    create_pipeline_parser,
    validate_paths,
    apply_env_overrides,
    STEPS,
)
from common.settings import get_config, get_env_settings
from common.monitoring.logger import init_logging, get_logger
from common.monitoring.idempotence import build_step_config_hash, tokenizer_fingerprint, should_skip_step, get_config_hash
from common.monitoring.manifests.pipeline_manifest import (
    build_pipeline_manifest,
    extract_step_summary,
    build_data_flow,
)
from common.monitoring.manifests.writer import write_manifest
from common.settings.paths import (
    tokenizer_dir,
    dataset_dir,
    shard_glob_pattern,
)

from scripts.stages.build_cleaned import main as run_cleaned
from scripts.stages.build_tokenizer import main as run_tokenizer
from scripts.stages.tokenized_cleaned import main as run_tokenize
from scripts.stages.build_final_dataset import main as run_build_dataset

logger = get_logger(__name__)

STEP_FUNCS = {
    "cleaning": run_cleaned,
    "tokenizer": run_tokenizer,
    "tokenization": run_tokenize,
    "dataset": run_build_dataset,
}
STEP_LABELS = {
    "cleaning": "A: ОЧИСТКА",
    "tokenizer": "B: ТОКЕНИЗАТОР",
    "tokenization": "C: ТОКЕНИЗАЦИЯ",
    "dataset": "D: ДАТАСЕТ",
}


def step_manifest_for(env, step: str) -> Path:
    # Маппинг: имя шага -> имя файла манифеста
    manifest_names = {
        "cleaning": "cleaning_manifest.json",
        "tokenizer": "tokenizer_manifest.json",
        "tokenization": "tokenized_manifest.json",  
        "dataset": "dataset_manifest.json",
    }
    return env.stages_manifests_dir / manifest_names[step]


def read_tokenizer_fp(env) -> str | None:
    manifest_path = env.stages_manifests_dir / "tokenizer_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return tokenizer_fingerprint(manifest) if manifest else None


def get_step_hash(step: str, stage: str, config, tok_fp: str | None) -> str:
    if step == "tokenizer":
        return build_step_config_hash("pt", "tokenizer",
                                      data=config.data, cleaning=config.cleaning)
    if step == "cleaning":
        return build_step_config_hash(stage, "cleaning",
                                      data=config.data, cleaning=config.cleaning)
    return build_step_config_hash(stage, step, data=config.data, tokenizer_fp=tok_fp)


def artifacts_ok(root: Path, stage: str, step: str) -> bool:
    if step == "tokenizer":
        return (tokenizer_dir(root) / "tokenizer.json").exists()
    if step == "tokenization":
        return any((root / "tokenized").rglob(shard_glob_pattern()))
    if step == "dataset":
        if stage == "align":
            return all((dataset_dir(root, s) / "preferences.parquet").exists()
                       for s in ("train", "val"))
        return all((dataset_dir(root, s) / "data.bin").exists()
                   for s in ("train", "val"))
    return True


def list_steps_status(env, root: Path, stage: str, config) -> None:
    logger.info("=== СТАТУС ШАГОВ (stage=%s) ===", stage)
    tok_fp = read_tokenizer_fp(env)
    for step in STEPS:
        manifest_path = step_manifest_for(env, step)
        step_hash = get_step_hash(step, stage, config, tok_fp)
        if manifest_path.exists() and should_skip_step(manifest_path, step_hash) \
                and artifacts_ok(root, stage, step):
            status = "✓ ВЫПОЛНЕН (актуален)"
        elif manifest_path.exists():
            status = "⚠ ВЫПОЛНЕН (требует пересборки)"
        else:
            status = "✗ НЕ ВЫПОЛНЕН"
        logger.info("  %s: %s", STEP_LABELS[step], status)


def build_and_write_pipeline_manifest(env, stage: str, config):
    """Собирает итоговый манифест из манифестов шагов в stages_manifests_dir."""
    manifests = {}
    for step in STEPS:
        path = step_manifest_for(env, step) # <--- Используем ту же функцию
        if path.exists():
            manifests[step] = json.loads(path.read_text(encoding="utf-8"))
        else:
            manifests[step] = None

    missing = [s for s, m in manifests.items() if not m]
    if missing:
        logger.error("Отсутствуют манифесты шагов: %s", ", ".join(missing))
        return False

    steps = {s: extract_step_summary(m, s) for s, m in manifests.items()}
    data_flow = build_data_flow(manifests["cleaning"], manifests["tokenizer"],
                                manifests["tokenization"], manifests["dataset"])

    pipeline_id = manifests["cleaning"].get(
        "run_id", datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S"))
    config_hash = get_config_hash({
        "stage": stage,
        "steps": {s: m["config_hash"] for s, m in manifests.items()},
    })
    metadata = {
        "script_version": "2.0.0",
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
    }

    manifest = build_pipeline_manifest(
        pipeline_id=pipeline_id,
        stage=stage,
        config_hash=config_hash,
        steps=steps,
        data_flow=data_flow,
        metadata=metadata,
    )
    output_path = env.stages_manifests_dir / "pipeline_manifest.json"
    write_manifest(output_path, manifest)
    logger.info("Итоговый манифест записан: %s", output_path)
    return True


def reuse_pt_tokenizer(paths: Paths) -> None:
    """Токенизатор обучается только на pt, остальные стадии берут его копию."""
    source = paths.work_dir(stage="pt")
    target = paths.work_dir()
    manifest = source / "manifests" / "tokenizer_manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Нет токенизатора стадии pt: {manifest}. Сначала прогони pt.")
    shutil.copytree(source / "tokenizer", target / "tokenizer", dirs_exist_ok=True)
    (target / "manifests").mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest, target / "manifests" / manifest.name)


def main() -> int:
    args = create_pipeline_parser().parse_args()
    paths = Paths(args.stage)
    info = {"project": "data", "stage": args.stage, "inputs": {"configs": paths.config_dir}}
    dry = args.dry_run or args.list_stages
    try:
        if args.stage != "pt" and not dry:
            reuse_pt_tokenizer(paths)
        if args.stage != "rlvr":
            code = run_pipeline(args)
        else:
            if not dry:
                from dataset.rlvr import build_rlvr_tasks

                stats = build_rlvr_tasks(paths.config_dir / "rlvr" / "data.yaml",
                                         paths.work_dir(), get_env_settings().hf_token)
                info["metrics"] = stats
            code = 0
    except Exception as error:
        write_final_manifest(paths.manifest, status="failed", error=str(error), **info)
        raise
    if not dry:
        work = paths.work_dir()
        write_final_manifest(
            paths.manifest, status="completed" if code == 0 else "failed",
            outputs={"dataset": work / "dataset", "tokenizer": work / "tokenizer"},
            error=None if code == 0 else f"pipeline завершился с кодом {code}, см. {work / 'logs'}",
            **info,
        )
    return code


def run_pipeline(args) -> int:

    try:
        validate_paths(args.config_dir, args.output_dir)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"Ошибка: {e}")
        return 1

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    env = get_env_settings()
    init_logging(log_level="DEBUG" if args.verbose else "INFO",
                run_id=run_id, log_to_file=True,
                log_dir=env.logs_dir)

    config = get_config(args.stage)
    root = env.output_dir

    if args.list_stages:
        list_steps_status(env, root, args.stage, config)
        return 0

    steps_to_run = args.steps or list(STEPS)
    if args.stage != "pt":
        steps_to_run = [s for s in steps_to_run if s != "tokenizer"]
    tok_fp = read_tokenizer_fp(env)

    needs_tok = {"tokenization", "dataset"} & set(steps_to_run)
    if needs_tok and tok_fp is None and "tokenizer" not in steps_to_run:
        logger.error("Шаги %s требуют токенизатор, но его манифест не найден. "
                     "Запусти сначала: --steps tokenizer (или полный прогон pt).",
                     ", ".join(sorted(needs_tok)))
        return 1

    logger.info("=" * 70)
    logger.info("ЗАПУСК ПАЙПЛАЙНА | run_id=%s | stage=%s", run_id, args.stage)
    logger.info("Шаги: %s", ", ".join(steps_to_run))
    logger.info("Output: %s", root)
    if args.dry_run:
        logger.info("РЕЖИМ DRY-RUN")
    if args.force:
        logger.info("РЕЖИМ FORCE: идемпотентность отключена")
    logger.info("=" * 70)

    total_start = time.perf_counter()
    completed = []

    for step in steps_to_run:
        label = STEP_LABELS[step]
        manifest_path = step_manifest_for(env, step)
        step_hash = get_step_hash(step, args.stage, config, tok_fp)

        if not args.force and should_skip_step(manifest_path, step_hash) \
                and artifacts_ok(root, args.stage, step):
            logger.info("--- %s (ПРОПУЩЕН, актуален) ---", label)
            completed.append(step)
            continue

        logger.info("--- ЗАПУСК: %s ---", label)
        step_start = time.perf_counter()
        if args.dry_run:
            logger.info("[DRY-RUN] Будет выполнен шаг: %s", label)
            completed.append(step)
            continue
        try:
            STEP_FUNCS[step](stage=args.stage)
            logger.info("✓ %s завершён за %.1fs", label, time.perf_counter() - step_start)
            completed.append(step)
        except Exception as e:
            logger.error("✗ %s упал: %s", label, e)
            logger.exception("Stack trace:")
            return 1
        if step == "tokenizer":
            tok_fp = read_tokenizer_fp(env)

    if completed and not args.dry_run:
        logger.info("=" * 70)
        logger.info("СБОРКА ИТОГОВОГО МАНИФЕСТА (stage=%s)", args.stage)
        try:
            build_and_write_pipeline_manifest(env, args.stage, config)
        except Exception:
            logger.warning("Не удалось собрать pipeline_manifest.json", exc_info=True)

    logger.info("=" * 70)
    logger.info("ПАЙПЛАЙН ЗАВЕРШЕН: %d/%d шагов за %.1fs",
                len(completed), len(steps_to_run), time.perf_counter() - total_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())