# Пайплайн обучения LLM

Второй проект трилогии. Гибкий и эффективный пайплайн для обучения генеративной языковой модели (LLM) с нуля, включая этапы предобучения (Pre-training), инструктирования (SFT) и обучения с подкреплением (RLFT). 

Принимает на вход оптимизированные бинарные датасеты и токенизатор, подготовленные первым проектом: [data_for_llm](https://github.com/Gigilocha/data_for_llm).

## 🎯 Цель

Предоставить полностью контролируемый, прозрачный и производительный процесс обучения языковых моделей. Проект избавлен от "магических" черных ящиков: архитектура модели, цикл обучения и система мониторинга реализованы явно, что дает полный контроль над каждым аспектом тренировки.

## ✨ Ключевые особенности

- **3 этапа обучения**: Pre-training (PT), Supervised Fine-Tuning (SFT) и Reinforcement Learning Fine-Tuning (RLFT).
- **Собственная архитектура Transformer**: Прозрачная реализация с нуля (`Multi-Head Attention`, `MLP`, `Transformer Block`) без излишних абстракций.
- **Продвинутый мониторинг**: Архитектура Observer (Publisher-Subscriber) через `MetricsBus`. Логи, MLflow, прогресс-бары с ETA и финальные манифесты собираются асинхронно и изолированно от тренировочного цикла.
- **Идемпотентность и Resume**: Умная система чекпоинтов и манифестов позволяет пропускать уже завершенные этапы или возобновлять обучение с последнего сохраненного шага без потери прогресса.
- **Высокая производительность чтения**: Загрузка плоских бинарных файлов (`data.bin`) с навигацией через `index.parquet` (результат работы `data_for_llm`), что обеспечивает максимальную скорость подачи данных в GPU.
- **Современный стек**: Управление зависимостями через `uv`, строгая типизация через Pydantic, конфигурация через YAML.

## 🔄 Связь с проектом data_for_llm

Этот проект является логическим продолжением [data_for_llm](https://github.com/Gigilocha/data_for_llm). 
Входные данные генерируются первым проектом и помещаются в директорию `inputs/` данного репозитория:
- Токенизатор (`inputs/tokenizer/`)
- Бинарные датасеты (`inputs/datasets/{pt,sft,rlft}/{train,val}/data.bin` + `index.parquet`)

## 🏗 Структура проекта

## 📁 Структура проекта
### Дерево логики проекта
```
project_root/
├── configs/ # ⚙️ Конфиги (Pydantic + YAML)
│ ├── model_config.yaml # Архитектура модели
│ ├── training_config.yaml # Гиперпараметры обучения
│ └── monitoring_config.yaml # Настройки мониторинга (логирование, MLflow, ETA)
├── inputs/ # 📥 Входные данные (из data_for_llm)
│ ├── datasets/ # pt/, sft/, rlft/ с подпапками train/ и val/
│ └── tokenizer/ # tokenizer.json и конфиги
├── scripts/ # 🚀 Точки входа (CLI)
│ ├── run_pt.py
│ ├── run_sft.py
│ └── run_rlft.py
├── src/
│ ├── common/ # 🧩 Инфраструктура (config, device, paths, monitoring)
│ ├── dataset/ # 📦 Dataloader для бинарных данных + индексов
│ ├── model/ # 🧠 Архитектура (transformer, attention, mlp, build_model)
│ └── training/ # 🎓 Циклы обучения (PT, SFT, RLFT, loop, checkpoint, optimizer)
├── outputs/ # 📤 Результаты (создаётся автоматически)
│ ├── checkpoints/ # Сохраненные веса модели
│ ├── manifests/ # JSON-сводки по стадиям (для идемпотентности)
│ ├── logs/ # Логи обучения
│ ├── mlflow/ # Артефакты и метрики MLflow
│ └── final/ # Готовая модель + итоговый manifest.json
└── tests/ # 🧪 Unit и интеграционные тесты
```

## 🚀 Быстрый старт

1. **Установка зависимостей:**
```
uv sync
```

2. **Настройка окружения:**
   Создайте файл `.env` в корне проекта (при необходимости укажите переменные для MLflow или пути к данным).

3. **Подготовка данных:**
   Убедитесь, что в папке `inputs/` находятся сгенерированные первым проектом файлы:
   - `inputs/datasets/pt/train/data.bin` и `index.parquet`
   - `inputs/tokenizer/tokenizer.json`

4. **Настройка конфигураций:**
   Отредактируйте файлы в папке `configs/` под ваши задачи:
   - `model_config.yaml`: размерность, количество слоев, голов внимания и т.д.
   - `training_config.yaml`: learning rate, batch size, расписание (cosine + warmup).
   - `monitoring_config.yaml`: частота логирования и настройки MLflow.

5.  **Запуск обучения:**
   ```
   # Предобучение (Pre-training)
   uv run scripts/run_pt.py

   # Дообучение на размеченных данных (Supervised Fine-Tuning)
   uv run scripts/run_sft.py

   # Обучение с подкреплением (RLFT)
   uv run scripts/run_rlft.py
   ```

## 📊 Система мониторинга

Мониторинг построен по паттерну Наблюдатель (Observer). Тренировочный цикл публикует события, а независимые приемники (sinks) их потребляют. Это устраняет дублирование кода и позволяет добавлять новые метрики без изменения основного цикла обучения.

```mermaid
graph TD
    A[TRAINING LOOP] -->|log_step: loss, lr, grad, memory| B(MetricsBus)
    B --> C[ConsoleSink<br>Консоль + файл с троттлингом]
    B --> D[MLflowSink<br>Графики, параметры, артефакты]
    B --> E[ManifestSink<br>Агрегация и сводка в JSON]
    B --> F[ProgressSink<br>tqdm + расчет ETA по токенам]
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style B fill:#bbf,stroke:#333,stroke-width:2px
    style C fill:#bfb,stroke:#333,stroke-width:2px
    style D fill:#bfb,stroke:#333,stroke-width:2px
    style E fill:#bfb,stroke:#333,stroke-width:2px
    style F fill:#bfb,stroke:#333,stroke-width:2px
```

### Просмотр метрик в MLflow
```
uv run mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db
```

## 🧪 Тестирование
```
# Запуск всех тестов
pytest

# Запуск с подробным выводом
pytest -v
```

## 📂 Структура входных и выходных данных

### Входные данные (inputs/)
```
inputs/
├── datasets/
│   ├── pt/train/       # data.bin, index.parquet (Pre-training)
│   ├── sft/train/      # data.bin, index.parquet (SFT)
│   └── rlft/train/     # data.bin, index.parquet (RLFT)
└── tokenizer/          # tokenizer.json, tokenizer_config.json
```

### Выходные данные (outputs/)
```
outputs/
├── checkpoints/        # checkpoint_N.pt (разбито по этапам pt/sft/rlft)
├── manifests/          # pt.json, sft.json, rlft.json (для resume/skip логики)
├── logs/               # Логи с таймстампами
├── mlflow/             # Трекинг экспериментов
└── final/              # Готовая к инференсу модель + итоговый manifest.json
```

## 📝 Лицензия

MIT


## 👤 Автор

Gigilocha 