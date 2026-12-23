# EVAL

Оценивает готовую модель стадии: `python projects/eval/scripts/pipeline.py --stage pt`.

- Конфиги: `configs/projects/eval/{<stage>,generate,benchmarks}.yaml`.
- Отчёт: `run_NNN/manifests/<stage>/eval_report.json`; всё, что не посчитано, перечислено в `skipped`.
