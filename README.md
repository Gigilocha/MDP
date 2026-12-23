# MDP — Model Development Project

Воспроизводимый цикл разработки небольшой языковой модели: от сырых данных до оценки,
пять стадий обучения, одна команда запуска.

    DATA -> MODEL -> TRAIN -> EVAL     на каждой стадии: pt -> mid -> sft -> align -> rlvr

Модель по умолчанию: декодер на ~125M параметров (12 слоёв, hidden 768, GQA 12/4 с QK-norm,
RoPE, SwiGLU, RMSNorm, контекст 512).

## Статус

Все пять стадий проходят сквозной прогон через оркестратор на крошечной модели и синтетических
локальных данных (CPU, без блочной маски внимания и `torch.compile`). Это проверка того, что части
стыкуются, а не качества модели. Полный запуск на GPU, источники HuggingFace, фильтр языка fastText
и бенчмарки ещё не проверялись. Результатов обучения в этом репозитории пока нет.

## Стадии

| Стадия | Данные | Обучение | Главная метрика |
|---|---|---|---|
| pt | текст | языковая модель | perplexity |
| mid | текст | то же, от весов pt, меньший learning rate | perplexity |
| sft | диалоги | loss только на репликах ассистента | perplexity, instruction rouge / exact |
| align | пары chosen / rejected | DPO против модели sft | preference_accuracy |
| rlvr | задача и эталон | GRPO: награда за верный ответ, KL к модели align | verifiable_accuracy |

## Архитектура

| Проект | Делает | Отдаёт |
|---|---|---|
| `projects/data` | загрузка, очистка, токенизатор, датасет | `dataset/{train,val}`, `tokenizer/` |
| `projects/model` | проверяет конфиг и собирает модель (пакет `model_core`) | `config.json` |
| `projects/train` | обучает ровно одну стадию | `model.pt` |
| `projects/eval` | оценивает готовую модель | `eval_report.json` |
| `orchestrator` | порядок стадий, запуски, проверка манифестов | `run_NNN/` |

Принципы:

- Каждый проект запускается отдельно и не знает об оркестраторе.
- Проекты обмениваются файлами и манифестами. Общий код только `model_core`.
- Пути проекта собраны в его классе `Paths`.
- Конфиги принадлежат эксперименту, результаты принадлежат запуску и не перезаписываются новыми запусками.
- Итоговая модель стадии: среднее весов по последним (до 10) чекпоинтам, один файл с конфигом и токенизатором.

## Установка

Нужен Python 3.12+ и PyTorch под вашу версию CUDA.

    pip install -r requirements.txt

Если `fasttext` не собирается (частый случай на Windows), поставьте `fasttext-wheel`.

Затем:

1. Скопируйте `projects/data/.env.example` в `projects/data/.env` и впишите `HF_TOKEN`.
2. Положите модель определения языка `lid.176.ftz` в `projects/data/models/`.
3. Проверьте конфиги эксперимента (раздел ниже).

## Перед первым запуском

- `data/tokenizer.yaml` задаёт словарь 4000, а `model/model.yaml` — 32000. Выберите одно значение
  для обоих. Словарь не больше 32767: `data.bin` пишется в int16.
- `data/mid/` повторяет конфиги pt. Укажите свои источники.
- Гиперпараметры `align` и `rlvr` и источник задач rlvr — стартовые, не подобранные.
- Для пробного прогона оставьте `stages: [pt]` и уменьшите `target_tokens` и `max_steps`.

## Запуск

    python orchestrator/scripts/main.py --experiment experiment_001           # новый запуск
    python orchestrator/scripts/main.py --experiment experiment_001 --run 1   # продолжить запуск 1

Новый запуск очищает `dump/`. Продолжить можно только тот запуск, чьи данные лежат в `dump/`.
При продолжении выполненные шаги с тем же конфигом пропускаются.

Один проект отдельно (по умолчанию `experiment_001/run_001`):

    python projects/model/scripts/pipeline.py --stage pt

## Структура

    experiments/<exp>/configs/orchestrator.yaml          список стадий
    experiments/<exp>/configs/projects/<project>/        конфиги проектов
    experiments/<exp>/run_NNN/manifests/<stage>/         манифесты и отчёты
    experiments/<exp>/run_NNN/models/<stage>/model.pt    готовые модели
    dump/<stage>/<project>/                              временное: данные, логи, чекпоинты
    cache/data/                                          кэш скачанных источников

## Контракт проекта

Вход: `--stage` и необязательные переменные `MDP_CONFIG_DIR`, `MDP_RUN_DIR`, `MDP_DUMP_DIR`,
`MDP_CACHE_DIR`, `MDP_PREV_STAGE`, `MDP_CONFIG_HASH`.

Выход: `manifests/<stage>/<project>.json` со статусом `completed` или `failed`, хешем конфига,
входами, выходами, метриками и текстом ошибки.

## Тесты

    pip install pytest
    python -m pytest projects/model/tests projects/train/tests

## Ограничения

- Генерация без KV-кэша: rlvr и метрики с генерацией медленные.
- Проверка ответа в rlvr: число сравнивается с последним числом ответа, текст целиком.
  Для кода и формул нужна своя функция в `model_core/generation.py`.
- Judge-оценка не реализована. Всё непосчитанное перечислено в `skipped` отчёта.
- Обучение рассчитано на одну GPU.
