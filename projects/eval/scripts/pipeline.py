"""EVAL: оценивает готовую модель одной стадии."""
import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT.parent / "model")]

from common.monitoring.final_manifest import write_final_manifest
from common.monitoring.logger import setup_logger
from common.settings.paths import ALL_STAGES, Paths


def evaluate(paths: Paths, logger) -> tuple[dict, dict]:
    import torch

    from common.settings import get_config
    from evaluation.generate.engine import generate_text
    from evaluation.metrics import compute_perplexity
    from evaluation import tasks
    from common.monitoring.efficiency.telemetry import TelemetryCollector, TelemetryConfig
    from model_core import load_model_package

    config = get_config(paths)
    rules = config.rules
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model_package(paths.model_file(), device=device)
    report, metrics = {"stage": paths.stage, "skipped": []}, {}

    val = paths.work_dir("data") / "dataset" / "val"
    val_bin = val / "data.bin"
    max_new = config.generate.max_new_tokens
    if rules.perplexity.enabled and val_bin.exists():
        metrics["perplexity"] = compute_perplexity(
            model, val_bin,
            context_length=rules.perplexity.context_length or model.context_length,
            batch_size=rules.perplexity.batch_size, device=device,
            max_batches=rules.perplexity.max_batches,
        )
    elif rules.perplexity.enabled:
        report["skipped"].append("perplexity: нет val/data.bin")

    if rules.benchmark.enabled:
        from evaluation.benchmarks.mc_bench import MultipleChoiceBenchmark

        report["benchmarks"] = []
        limit = rules.benchmark.max_samples or 100
        for language, group in config.benchmarks.languages.items():
            for source in group.sources:
                if source.type == "qa":
                    result = tasks.qa_accuracy(model, tokenizer, source, limit, max_new, device)
                else:
                    settings = source.model_dump() | {"max_samples": limit}
                    result = MultipleChoiceBenchmark(settings).evaluate(model, tokenizer, device=device)
                report["benchmarks"].append({"language": language, **result})
                metrics[f"accuracy_{source.name}"] = result["accuracy"]

    if rules.generation_samples.enabled:
        report["sample"] = generate_text(model, tokenizer, "Москва — это", config.generate, device=device).text

    rule = getattr(rules, "instruction_following", None)
    if rule is not None and rule.enabled:
        value = None
        if rule.metric == "judge":
            report["skipped"].append("instruction_following: metric=judge не реализована")
        elif val_bin.exists():
            value = tasks.instruction_following(model, tokenizer, val, rule.metric,
                                                rules.generation_samples.num_samples * 10, max_new, device)
            if value is None:
                report["skipped"].append("instruction_following: в val нет диалогов")
        else:
            report["skipped"].append("instruction_following: нет val/data.bin")
        if value is not None:
            metrics[f"instruction_{rule.metric}"] = value

    rule = getattr(rules, "preference_accuracy", None)
    if rule is not None and rule.enabled:
        pairs = val / "preferences.parquet"
        value = tasks.preference_accuracy(model, tokenizer, pairs, 500, device) if pairs.exists() else None
        if value is None:
            report["skipped"].append("preference_accuracy: на этой стадии нет пар")
        else:
            metrics["preference_accuracy"] = value

    if (val / "tasks.parquet").exists():
        value = tasks.verifiable_accuracy(model, tokenizer, val / "tasks.parquet", 200, max_new, device)
        if value is not None:
            metrics["verifiable_accuracy"] = value

    if rules.occupancy.enabled:
        telemetry = TelemetryCollector(
            TelemetryConfig(memory_probe=rules.occupancy.memory_probe), stage=paths.stage)
        telemetry.stage_start()
        for i in range(rules.occupancy.num_prompts):
            with telemetry.request(f"req_{i}", prompt_tokens=10, task_type="generate") as handle:
                generate_text(model, tokenizer, "Москва — это", config.generate,
                              device=device, telemetry_handle=handle)
        report["efficiency"] = telemetry.finish()

    report["metrics"] = metrics
    output = paths.run / "manifests" / paths.stage / "eval_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for note in report["skipped"]:
        logger.warning("Пропущено: %s", note)
    return {"report": output}, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="MDP EVAL")
    parser.add_argument("--stage", choices=ALL_STAGES, required=True)
    stage = parser.parse_args().stage
    paths = Paths(stage)
    logger = setup_logger("eval", paths.work_dir() / "logs" / "eval.log")
    info = {"project": "eval", "stage": stage, "inputs": {"model": paths.model_file()}}
    try:
        outputs, metrics = evaluate(paths, logger)
    except Exception as error:
        write_final_manifest(paths.manifest, status="failed", error=str(error), **info)
        raise
    write_final_manifest(paths.manifest, status="completed", outputs=outputs, metrics=metrics, **info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
