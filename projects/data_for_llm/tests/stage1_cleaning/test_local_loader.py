import pytest
import pandas as pd
from pathlib import Path
from dataset.io.loaders.pt_loader import load_documents
from dataset.document import Document

pytestmark = pytest.mark.unit


@pytest.fixture
def local_parquet(tmp_path):
    """Создает временный parquet файл с колонкой text."""
    path = tmp_path / "local_data.parquet"
    data = {
        "text": ["Первый локальный текст", "Второй локальный текст", "Третий"],
        "meta": ["a", "b", "c"]
    }
    df = pd.DataFrame(data)
    df.to_parquet(path)
    return path


def test_load_local_parquet(local_parquet):
    source_cfg = {
        "name": "my_local",
        "kind": "local",
        "location": str(local_parquet),
        "text_field": "text"
    }
    lang_cfg = {"profile": "prose"}
    
    docs = list(load_documents(
        lang_name="ru",
        lang_cfg=lang_cfg,
        source_cfg=source_cfg
    ))
    
    assert len(docs) == 3
    assert all(isinstance(d, Document) for d in docs)
    assert docs[0].text == "Первый локальный текст"
    assert docs[0].source == "my_local"
    assert docs[0].language == "ru"
    assert docs[0].profile == "prose"
    assert docs[1].text == "Второй локальный текст"


def test_load_local_parquet_missing_file(tmp_path):
    source_cfg = {
        "name": "missing",
        "kind": "local",
        "location": str(tmp_path / "does_not_exist.parquet"),
        "text_field": "text"
    }
    
    with pytest.raises(FileNotFoundError, match="Локальный файл не найден"):
        list(load_documents("ru", {"profile": "prose"}, source_cfg))


def test_load_local_invalid_kind():
    source_cfg = {"name": "bad", "kind": "ftp", "location": "x"}
    with pytest.raises(ValueError, match="Неизвестный тип источника"):
        list(load_documents("ru", {"profile": "prose"}, source_cfg))