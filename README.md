# MDP — Model Development Project

Четыре независимых проекта и оркестратор. Проекты не импортируют друг друга напрямую, кроме пакета
`model_core` (MODEL), через который TRAIN и EVAL собирают и загружают модель.

    DATA -> MODEL -> TRAIN -> EVAL     на каждой стадии: pt -> mid -> sft -> align -> rlvr

## Стадии

| Стадия | Данные | Обучение | Главная метрика EVAL |
|---|---|---|---|
| pt | текст | языковая модель | perplexity |
| mid | текст (свои источники) | то же, от весов pt, меньший lr | perplexity |
| sft | диалоги | loss только на репликах ассистента | perplexity, instruction rouge / exact |
| align | пары chosen / rejected | DPO против модели sft | preference_accuracy |
| rlvr | задача + эталон | GRPO, награда за верный ответ, KL к модели align | verifiable_accuracy |

Перед настоящим запуском:

- `data/mid/*.yaml` — копия конфигов pt. Поставь свои источники, иначе mid повторит pt.
- Ответ в rlvr проверяется просто: числовой эталон сравнивается с последним числом, текстовый целиком.
  Для кода или формул нужен свой `is_correct` в `model_core/generation.py`.
- Генерация идёт без KV-кэша, поэтому rlvr и метрики с генерацией медленные.
- Judge-метрика в instruction_following не реализована и попадает в `skipped`.

## Раскладка

    experiments/<exp>/configs/orchestrator.yaml        стадии
    experiments/<exp>/configs/projects/<project>/      конфиги (не копируются в запуски)
    experiments/<exp>/run_NNN/manifests/<stage>/       итоговые манифесты
    experiments/<exp>/run_NNN/models/<stage>/model.pt  конфиг + веса + токенизатор
    dump/<stage>/<project>/                            временное: данные, логи, чекпоинты
    cache/data/                                        кэш скачанных источников HuggingFace

## Запуск

    pip install -r requirements.txt
    copy projects\data\.env.example projects\data\.env    # вписать HF_TOKEN, положить lid.176.ftz в projects/data/models
    python orchestrator/scripts/main.py --experiment experiment_001          # новый запуск
    python orchestrator/scripts/main.py --experiment experiment_001 --run 1  # продолжить запуск 1

Новый запуск очищает `dump/`. Продолжить можно только тот запуск, чьи данные лежат в `dump/`.

Один проект отдельно (пути по умолчанию — `experiment_001/run_001`):

    python projects/model/scripts/pipeline.py --stage pt

Тесты: `python -m pytest projects/model/tests projects/train/tests`

## Контракт проекта

Вход: `--stage` и переменные `MDP_CONFIG_DIR`, `MDP_RUN_DIR`, `MDP_DUMP_DIR`, `MDP_CACHE_DIR`,
`MDP_PREV_STAGE`, `MDP_CONFIG_HASH` (все необязательные). Выход: `manifests/<stage>/<project>.json`
со статусом `completed` или `failed`, конфиг-хешем, входами, выходами и метриками.
Пути каждого проекта собраны в его классе `Paths`.
