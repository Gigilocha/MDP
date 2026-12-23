import sys
from pathlib import Path

_SHARED_MODEL_SRC = Path(__file__).resolve().parents[2] / "model_core" / "src"
if str(_SHARED_MODEL_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_MODEL_SRC))

# eval_llm/scripts/pipeline.py
import argparse
import torch
import time
from pathlib import Path
import json

from common.settings import get_config
from common.settings.cli import parse_args
from common.monitoring.logger import setup_logger
from model_core import load_model_package
from evaluation.benchmarks.mc_bench import MultipleChoiceBenchmark
from evaluation.generate.engine import generate_text
from common.monitoring.efficiency.telemetry import TelemetryCollector, TelemetryConfig

from evaluation.metrics import compute_perplexity

def main():
    args = parse_args()

    logger = setup_logger("eval", Path("outputs/logs/eval.log"))
    logger.info(f"=== Запуск оценки для {args.model_type} ===")
    
    config = get_config(args.model_type)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Инициализация телеметрии
    tel = TelemetryCollector(TelemetryConfig(), stage=args.model_type)
    tel.stage_start()

    # 2. Загрузка модели
    with tel.model_loading():
        model, tokenizer = load_model_package(Path(config.env.model_dir), device=device)

    # 3. Perplexity (метрики)
    logger.info("Считаем Perplexity...")
    val_bin_path = Path(config.env.val_bin_path) # Путь к val.bin из data_for_llm
    if val_bin_path.exists():
        ppl = compute_perplexity(model, str(val_bin_path), context_length=512, device=device, max_batches=50)
    else:
        logger.warning("val.bin не найден, пропускаем Perplexity")
        ppl = None

    # 4. Бенчмарк (Multiple Choice)
    logger.info("Запускаем бенчмарк...")
    bench_cfg = {
        "name": "hellaswag", "kind": "hf", "location": "Rowan/hellaswag",
        "split": "validation", "question_field": "ctx", 
        "options_field": "endings", "answer_field": "label", "max_samples": 50
    }
    bench = MultipleChoiceBenchmark(bench_cfg)
    bench_res = bench.evaluate(model, tokenizer, device=device)

    # 5. Генерация (Sanity Check)
    logger.info("Генерируем пример...")
    with tel.request("req_1", prompt_tokens=10, task_type="generate") as handle:
        gen_res = generate_text(model, tokenizer, "Москва — это", config.generate, device=device, telemetry_handle=handle)

    # 6. Сборка манифеста
    eff_stats = tel.finish()
    manifest = {
        "model_type": args.model_type,
        "metrics": {"perplexity": ppl},
        "benchmarks": [bench_res],
        "generation_example": gen_res.text,
        "efficiency": eff_stats
    }
    
    # 7. Сохранение
    out_dir = Path("../../projects_artifacts/eval_llm_artifacts/manifests")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.model_type}_eval_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
        
    logger.info("=== Оценка завершена! ===")
    print(f"Perplexity: {ppl}")
    print(f"HellaSwag Accuracy: {bench_res['accuracy']:.2%}")
    print(f"Generation: {gen_res.text[:100]}...")

if __name__ == "__main__":
    main()