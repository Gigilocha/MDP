import pytest
from dataset.cleaning.dedup.fuzzy import FuzzyDeduplicator

pytestmark = pytest.mark.unit


def test_fuzzy_dedup_exact_match():
    dedup = FuzzyDeduplicator(threshold=0.8)
    text = "Это тестовый документ на русском языке для проверки дедупликации."
    
    # Первый раз — не дубликат
    assert dedup.is_duplicate(text) is False
    # Второй раз (тот же текст) — дубликат (100% совпадение)
    assert dedup.is_duplicate(text) is True


def test_fuzzy_dedup_near_match():
    dedup = FuzzyDeduplicator(threshold=0.8)
    
    text1 = "Это тестовый документ на русском языке для проверки дедупликации."
    # Меняем одно слово (из 8) -> ~87% совпадение, должно быть дубликатом
    text2 = "Это тестовый документ на русском языке для проверки алгоритма."
    
    assert dedup.is_duplicate(text1) is False
    assert dedup.is_duplicate(text2) is True


def test_fuzzy_dedup_unique():
    dedup = FuzzyDeduplicator(threshold=0.8)
    
    text1 = "Это тестовый документ на русском языке для проверки дедупликации."
    # Совершенно другой текст
    text2 = "Совершенно другой текст про погоду и природу, который не похож на первый."
    
    assert dedup.is_duplicate(text1) is False
    assert dedup.is_duplicate(text2) is False


def test_fuzzy_dedup_short_text():
    dedup = FuzzyDeduplicator(threshold=0.8)
    # Текст короче 5 слов (n=5) -> ngrams пустой, не дубликат
    assert dedup.is_duplicate("Короткий текст") is False
    assert dedup.is_duplicate("Короткий текст") is False  # Все еще не дубликат