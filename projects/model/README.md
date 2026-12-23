# MODEL

Проверяет `configs/projects/model/model.yaml`, собирает модель и пишет конфиг в `dump/<stage>/model/config.json`. Не обучает.

Пакет `model_core`: `build_model`, `save_model_package`, `load_model_package` (один файл: конфиг, веса, токенизатор).
`python projects/model/scripts/pipeline.py --stage pt`
