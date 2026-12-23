# TRAIN

Одна стадия за запуск: `python projects/train/scripts/pipeline.py --stage sft` (нужны выходы DATA и MODEL, а после pt — модель предыдущей стадии).

- Конфиг: `configs/projects/train/<stage>.yaml`.
- Чекпоинты и логи: `dump/<stage>/train/`. Прерванный запуск продолжается с последнего чекпоинта.
- Итог: среднее по последним 10 чекпоинтам в `run_NNN/models/<stage>/model.pt`.
