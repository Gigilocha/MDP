# DATA

Готовит датасет одной стадии: `python projects/data/scripts/pipeline.py --stage pt` (`--dry-run` — проверка без записи).

- Конфиги: `configs/projects/data/<stage>/{data,cleaning}.yaml`, общий `tokenizer.yaml`. Для rlvr только `data.yaml`.
- Токенизатор обучается на pt, остальные стадии берут его копию.
- Выход в `dump/<stage>/data/dataset/{train,val}/`: pt, mid, sft — `data.bin` + `index.parquet`; align — `preferences.parquet`; rlvr — `tasks.parquet`.
- `.env` (по образцу `.env.example`): `HF_TOKEN`, `FASTTEXT_LANG_MODEL`.
- Локальные источники: pt/mid — parquet с колонкой `text`, остальные — jsonl.
