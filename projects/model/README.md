# model - часть проекта MDP, хранит конфигурации моделей и вспомогательные функции 

Единый источник реализации архитектуры модели для проектов MDP.

## Ответственность

- архитектуры Transformer и их блоки;
- переиспользуемые компоненты (attention, MLP, normalization, positional primitives);
- реестр архитектур и сборка модели по конфигурации;
- загрузка model package (`config.json`, `model.pt`, tokenizer files`).

`model` не отвечает за обучение, оптимизаторы, датасеты, метрики или бенчмарки.

## API

```python
from model_core import build_model, load_model_package

model = build_model(training_config)
model, tokenizer = load_model_package(model_dir, device="cuda")
```

Пакет расположен в `src/model`. Исполняемые pipeline-скрипты `llm` и `eval_llm` добавляют этот каталог в `sys.path`, поэтому оба проекта используют одну реализацию.

## Формат артефакта

```text
model_package/
├── config.json
├── model.pt
└── tokenizer files...
```

Зависимости рантайма: PyTorch и Transformers. `model` импортируется из исходников репозитория; для отдельного окружения установите эти зависимости в окружение соответствующего worker.
