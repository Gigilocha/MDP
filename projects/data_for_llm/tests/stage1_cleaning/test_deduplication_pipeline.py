import pytest
from unittest.mock import patch, MagicMock
from types import SimpleNamespace
from dataset.sampling.sampler import sample_source
from dataset.cleaning.dedup.fuzzy import Deduplicator
from dataset.io.writers.writer import Writer
from dataset.cleaning.cleaner import Cleaner
from dataset.document import Document

pytestmark = pytest.mark.integration


@pytest.fixture
def mock_cleaner():
    """Cleaner, который просто возвращает текст как есть."""
    cleaner = MagicMock(spec=Cleaner)
    cleaner.clean.side_effect = lambda text: text if text else None
    return cleaner


@pytest.fixture
def mock_writer():
    """Мок Writer, который запоминает записанные документы."""
    writer = MagicMock(spec=Writer)
    writer.added_docs = []
    writer.add.side_effect = lambda doc: writer.added_docs.append(doc)
    return writer


@patch("dataset.sampling.sampler.load_documents")
def test_dedup_skips_duplicates(
    mock_load_docs, mock_cleaner, mock_writer, tmp_path
):
    # 3 документа: 2 одинаковых, 1 уникальный
    fake_docs = [
    Document(id="1", text="same text", source="s", language="ru", profile="prose"),
    Document(id="2", text="same text", source="s", language="ru", profile="prose"),
    Document(id="3", text="unique text", source="s", language="ru", profile="prose"),
    ]
    mock_load_docs.return_value = fake_docs

    dedup = Deduplicator()
    
    written = sample_source(
        source_cfg={"name": "s", "location": "x"},
        lang_cfg={"profile": "prose"},
        lang_name="ru",
        cleaner=mock_cleaner,
        budget_chars=10000,
        train_writer=mock_writer,
        val_writer=mock_writer,
        val_split_ratio=0.0,  # все в train
        split_salt="v1",
        deduplicator=dedup,  # <--- передаем дедупликатор
    )

    # Должно записаться 2 документа (один дубликат отсеян)
    assert len(mock_writer.added_docs) == 2
    assert written["train"]["docs"] == 2
    assert written["train"]["chars"] == len("same text") + len("unique text")


@patch("dataset.sampling.sampler.load_documents")
def test_dedup_global_across_sources(
    mock_load_docs, mock_cleaner, mock_writer, tmp_path
):
    # Первый источник возвращает документ
    docs_source1 = [Document(id="1", text="shared text", source="s1", language="ru", profile="prose")]
    # Второй источник возвращает тот же самый текст
    docs_source2 = [Document(id="2", text="shared text", source="s2", language="ru", profile="prose")]

    dedup = Deduplicator()

    # Вызов 1: source1
    mock_load_docs.return_value = docs_source1
    sample_source(
        source_cfg={"name": "s1", "location": "x"},
        lang_cfg={"profile": "prose"},
        lang_name="ru",
        cleaner=mock_cleaner,
        budget_chars=10000,
        train_writer=mock_writer,
        val_writer=mock_writer,
        val_split_ratio=0.0,
        split_salt="v1",
        deduplicator=dedup,
    )

    # Вызов 2: source2 (должен отсеять дубликат)
    mock_load_docs.return_value = docs_source2
    sample_source(
        source_cfg={"name": "s2", "location": "x"},
        lang_cfg={"profile": "prose"},
        lang_name="ru",
        cleaner=mock_cleaner,
        budget_chars=10000,
        train_writer=mock_writer,
        val_writer=mock_writer,
        val_split_ratio=0.0,
        split_salt="v1",
        deduplicator=dedup,
    )

    # Записался только 1 документ (из первого источника)
    assert len(mock_writer.added_docs) == 1
    assert mock_writer.added_docs[0].source == "s1"