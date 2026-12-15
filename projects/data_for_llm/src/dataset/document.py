from dataclasses import dataclass,  field


'''
Заметка:
    Файл document.py содержит класс Document, который представляет собой единицу корпуса данных.
    Единица корпуса. Проходит через все слои пайплайна:
        loader → clean_stream → tokenizer → writer.

    Неизменяема (frozen=True). Правки — только через dataclasses.replace:
        doc2 = replace(doc, text="новый текст")

    Поля:
        id         — уникальный идентификатор (стабильный между запусками!)
        text       — сырой или очищенный текст
        source     — откуда пришёл (имя источника из конфига: ru_web, en_web, python)
        language   — язык документа (ru, en, python) — по нему выбирается Cleaner
        profile    — тип данных (prose, code) — определяет набор правил очистки
        parent_id  — для чанков: id исходного документа до split_long.
                    None, если документ не резался. Нужен для распределения
                    по корзинам train/val (корзина считается от parent_id или id,
                    чтобы куски одного документа не разъехались).
'''


@dataclass(frozen=True, slots=True)
class Message:
    """Сообщение в диалоге для SFT и DPO"""
    role: str        # system | user | assistant | tool
    content: str

@dataclass(frozen=True, slots=True)
class Document:          # PT — как был, не трогаем
    """Единица корпуса данных для PT"""
    id: str
    text: str
    source: str
    language: str
    profile: str
    parent_id: str | None = None

@dataclass(frozen=True, slots=True)
class SFTDocument:
    """Единица корпуса данных для SFT"""
    id: str
    messages: list[Message]
    source: str
    language: str
    profile: str
    parent_id: str | None = None

@dataclass(frozen=True, slots=True)
class DPODocument:
    """Единица корпуса данных для DPO (Alignment)"""
    id: str
    prompt: list[Message]
    chosen: str
    rejected: str
    source: str
    language: str
    profile: str
    parent_id: str | None = None