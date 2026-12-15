# Data-for-LLM

Пайплайн для автоматической подготовки данных для обучения языковых моделей (LLM). 
Превращает сырые тексты из интернета (или локальных файлов) в готовый бинарный датасет, который можно сразу подавать в модель.

## 🎯 Зачем это нужно?
Обучение LLM требует огромного количества чистых данных. Этот проект берет на себя всю рутину:
- Скачивает данные из HuggingFace или берет локальные файлы.
- Очищает текст от HTML, мусора и дубликатов.
- Обучает собственный BPE-токенизатор под твои языки.
- Собирает всё в единый бинарный файл (`data.bin`) с правильным перемешиванием (Shuffle).

## ✨ Ключевые особенности
- **4 чистые стадии**: Очистка → Токенизатор → Токенизация → Сборка датасета.
- **Идемпотентность**: Если данные уже скачаны и обработаны, пайплайн пропустит этап (по хешу конфига).
- **Умная дедупликация**: Точная (по хешу текста) и неточная (по N-граммам) для удаления копий.
- **Weighted Round-Robin**: Идеальное соблюдение пропорций между языками и источниками.
- **Поддержка локальных данных**: Можно обучаться на своих `.parquet` файлах, не скачивая интернет.
- **Манифесты**: Каждый этап оставляет «паспорт» с метриками и распределением данных.

---

## 🏗 Как устроен пайплайн (4 стадии)

Пайплайн запускается одной командой и проходит 4 этапа:

### Этап 1: Очистка (`--stage cleaned`)
- Читает сырые данные (HF или локальные).
- Очищает текст (HTML, пробелы, невидимые символы, мусор).
- Удаляет дубликаты (глобально между всеми источниками).
- Сохраняет очищенные тексты по папкам `output/cleaned/{lang}/{source}/`.

### Схема 1 этапа:
```mermaid
flowchart TD
    %% Стили
    classDef input fill:#f9f,stroke:#333,stroke-width:2px;
    classDef process fill:#bbf,stroke:#333,stroke-width:2px;
    classDef storage fill:#bfb,stroke:#333,stroke-width:2px;
    classDef check fill:#fbb,stroke:#333,stroke-width:2px;

    %% Источники
    HF["HuggingFace Dataset\n(Стримминг)"]:::input
    Local["Локальный файл\n(.parquet)"]:::input
    
    %% Основной поток
    Loader["Loader\n(итератор)"]:::process
    
    HF -->|kind: hf| Loader
    Local -->|kind: local| Loader
    
    Loader -->|Document| Cleaner["Cleaner\n(14 правил очистки)"]:::process
    
    Cleaner -->|Очищенный текст| Dedup{"Дедупликатор?"}:::check
    
    Dedup -->|Нет| Split{"Train/Val\nSplit?"}:::check
    Dedup -->|Да| Drop1["Удаление дубликата"]:::process
    
    Split -- "crc32 % 100 < ratio" --> Val["Val Writer"]:::storage
    Split -->|Иначе| Train["Train Writer"]:::storage
    
    Train -->|Parquet| Storage[("output/cleaned/\nlang/source/train/")]:::storage
    Val -->|Parquet| Storage
    
    %% Манифест
    Storage --> Manifest["Генерация\nmanifest.json"]:::process
    Manifest --> FinalManifest[("output/cleaned/\nmanifest.json")]:::storage
```

### Этап 2: Токенизатор (`--stage tokenizer`)
- Берет срез (например, 2 млн символов) из очищенных данных.
- Обучает BPE-токенизатор (через `tokenizers` от HuggingFace).
- Оценивает качество (compression ratio, roundtrip).
- Сохраняет токенизатор в `output/tokenizer/`.

Схема 2 этапа:
```mermaid
flowchart TD
    %% Стили
    classDef input fill:#f9f,stroke:#333,stroke-width:2px;
    classDef process fill:#bbf,stroke:#333,stroke-width:2px;
    classDef storage fill:#bfb,stroke:#333,stroke-width:2px;
    classDef check fill:#fbb,stroke:#333,stroke-width:2px;

    %% Входные данные
    Cleaned["(output/cleaned/\nlang/source/train/)"]:::storage
    
    %% Основной поток
    SliceBuilder["Slice Builder\n(Сбор среза по языкам)"]:::process
    Cleaned -->|"Читает Parquet"| SliceBuilder
    
    SliceBuilder -- "Список текстов\n(например, 2 млн символов)" --> SampleFile[(tokenizer_sample/\nsample.parquet)]:::storage
    
    %% Обучение
    Trainer["train_tokenizer\n(Обучение BPE)"]:::process
    SampleFile -->|"Читает тексты"| Trainer
    
    Trainer -->|"Создает"| TokenizerObj["Объект Tokenizer\n(vocab_size=2000)"]:::process
    
    %% Оценка
    Evaluator["evaluate_tokenizer\n(Compression, Roundtrip)"]:::process
    TokenizerObj -->|"Проверка"| Evaluator
    
    %% Сохранение
    TokenizerObj -->|"Save Pretrained"| TokDir[(output/tokenizer/\ntokenizer.json)]:::storage
    Evaluator -->|"Метрики"| Manifest["Генерация\nmanifest.json"]:::process
    
    TokDir --> Manifest
    Manifest --> FinalManifest[(output/tokenizer/\nmanifest.json)]:::storage
```

### Этап 3: Токенизация (`--stage tokenize_data`)
- Читает все очищенные тексты.
- Переводит их в токены (числа) с помощью обученного токенизатора.
- Сохраняет токенизированные данные в `output/tokenized/`.

Схема 3 этапа:
```mermaid
flowchart TD
    %% Стили
    classDef input fill:#f9f,stroke:#333,stroke-width:2px;
    classDef process fill:#bbf,stroke:#333,stroke-width:2px;
    classDef storage fill:#bfb,stroke:#333,stroke-width:2px;
    classDef check fill:#fbb,stroke:#333,stroke-width:2px;

    %% Входные данные
    Cleaned[(output/cleaned/\nlang/source/train/)]:::storage
    TokDir[(output/tokenizer/\ntokenizer.json)]:::storage
    
    %% Основной поток
    Loader[Загрузка токенизатора]:::process
    TokDir --> Loader
    
    Reader[Итератор по очищенным данным]:::process
    Cleaned -- "Читает Parquet" --> Reader
    
    Loader -- "Передает объект" --> Encoder[Кодирование текста\nв токены]:::process
    Reader -- "Передает текст" --> Encoder
    
    Encoder -- "Список токенов" --> TypeCheck{dtype?}:::check
    
    TypeCheck -- "vocab < 65536" --> Int16[int16]:::process
    TypeCheck -- "vocab >= 65536" --> Int32[int32]:::process
    
    Int16 --> Writer[Запись в новый Parquet]:::process
    Int32 --> Writer
    
    Writer -- "Пишет токены" --> Tokened[(output/tokenized/\nlang/source/train/)]:::storage
    
    %% Статистика
    Writer -- "Сбор статистики" --> Stats[Подсчет токенов\nи средней длины]:::process
    Stats --> Manifest[Генерация\nmanifest.json]:::process
    Manifest --> FinalManifest[(output/tokenized/\nmanifest.json)]:::storage
```

### Этап 4: Сборка датасета (`--stage build_dataset`)
- Открывает потоки токенизированных данных.
- Берет документы из языков в нужных пропорциях (Weighted Round-Robin).
- Перемешивает через `ShuffleBuffer` и оборачивает в `BOS/EOS`.
- Пишет финальный `data.bin` (сплошной поток токенов) и `index.parquet` (навигация по документам).
- Проверяет целостность и пишет финальный манифест.

Схема 4 этапа:
```mermaid
flowchart TD
    %% Стили
    classDef input fill:#f9f,stroke:#333,stroke-width:2px;
    classDef process fill:#bbf,stroke:#333,stroke-width:2px;
    classDef storage fill:#bfb,stroke:#333,stroke-width:2px;
    classDef check fill:#fbb,stroke:#333,stroke-width:2px;

    %% Входные данные
    Tokened_RU[(output/tokenized/ru/...\ntrain/)]:::storage
    Tokened_EN[(output/tokenized/en/...\ntrain/)]:::storage
    Tokizer[(output/tokenizer/)]:::storage
    
    %% Основной поток
    Tokizer -->|Загрузка| SystemInit[Инициализация\nBinWriter + ShuffleBuffer]:::process
    
    Tokened_RU -->|Поток 1| Chain_RU["Chain Sources\n(ru_web + ru_wiki)"]:::process
    Tokened_EN -->|Поток 2| Chain_EN["Chain Sources\n(en_web)"]:::process
    
    Chain_RU -->|Документ 1| RR["Weighted Round-Robin\n(Кто отстает по бюджету?)"]:::check
    Chain_EN -->|Документ 2| RR
    
    RR -- "Берем документ\nиз отстающего потока" --> Wrap[Обернуть в BOS/EOS]:::process
    
    Wrap -->|Токены| BufferCheck{Бюджет\nпревышен?}:::check
    
    BufferCheck -->|Да| Drop[Пропустить документ]:::process
    BufferCheck -->|Нет| ShuffleBuf["ShuffleBuffer\n(Накопление и шафл)"]:::process
    
    ShuffleBuf -->|При заполнении| BinWrite["BinWriter\n(Запись в бинарник)"]:::process
    
    BinWrite -->|Токены| DataBin[(output/dataset/\ndata.bin)]:::storage
    BinWrite -->|Смещения| IndexParquet[(output/dataset/\nindex.parquet)]:::storage
    
    %% Финализация
    Chain_RU -->|Конец данных| Flush[Flush Buffer]:::process
    Chain_EN -->|Конец данных| Flush
    Flush -->|Остатки| BinWrite
    
    DataBin --> Verify["Проверка целостности\n(Sanity Check)"]:::check
    IndexParquet --> Verify
    
    Verify -->|Успех| Manifest[Генерация\nmanifest.json]:::process
    Manifest --> FinalManifest[(output/dataset/\nmanifest.json)]:::storage
```

---

## 🚀 Быстрый старт

1. **Установка зависимостей:**
   ```
   uv sync
   ```

2. Настройка .env:

    Создай файл .env в корне и добавь токен HuggingFace (если качаешь оттуда):
    ```
    HF_TOKEN=hf_твой_токен
    ```

3. Настройка конфигов:

    configs/data_config.yaml — какие языки, источники и сколько токенов качать.

    configs/cleaning_config.yaml — какие правила очистки применять.

    configs/tokenizer_config.yaml — размер словаря и параметры токенизатора.

4. Запуск всего пайплайна:
    ```
    uv run scripts/pipeline.py --stage all
    ```

5. Запуск отдельной стадии:
    ```
    # Этап очистки
    uv run scripts/pipeline.py --stage cleaned

    # Этап токенизатора
    uv run scripts/pipeline.py --stage tokenizer

    # Этап токенизации
    uv run scripts/pipeline.py --stage tokenize_data

    # Этап сборки датасета
    uv run scripts/pipeline.py --stage build_dataset
    ```

---

## 📂 Структура проекта

```
src/
├── common/       # Конфиги, логгер, пути, хеширование
├── dataset/      # Очистка, дедуп, сэмплинг, сборка бинарника
├── tokenizer/    # Обучение и оценка токенизатора
└── manifest/     # Сборка JSON-манифестов
scripts/          # Скрипты запуска (pipeline.py и этапы)
configs/          # YAML-конфиги
tests/            # Тесты (unit, integration, e2e)
```

---

## 🧪 Тестирование
```
# Быстрые unit-тесты
pytest -m unit

# Полный прогон (включая e2e)
pytest
```

---

## Лицензия 

MIT

---

## Автор 

Gigilocha