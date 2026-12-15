from typing import Any


def _norm(v: Any) -> str:
    return str(v).strip().casefold()


class RowFilter:
    """Фильтр №1: отбор сырых строк по колонкам-меткам (language, язык prog., категория).

    Несколько фильтров комбинируются через И. Пустой список = пропускать всё.
    Сравнение регистронезависимое, value может быть списком допустимых значений.
    """

    def __init__(self, filters):
        self._checks: list[tuple[str, set[str]]] = []
        for f in filters or []:
            field = f["field"] if isinstance(f, dict) else f.field
            value = f["value"] if isinstance(f, dict) else f.value
            allowed = value if isinstance(value, (list, tuple, set)) else [value]
            self._checks.append((field, {_norm(a) for a in allowed}))

    def __call__(self, row: dict) -> bool:
        for field, allowed in self._checks:
            v = row.get(field)
            if v is None or _norm(v) not in allowed:
                return False
        return True


def build_row_filter(source_cfg, default=None) -> RowFilter:
    """Читает filters из конфига (dict или pydantic). default — запасной фильтр."""
    filters = (
        source_cfg.get("filters")
        if isinstance(source_cfg, dict)
        else getattr(source_cfg, "filters", None)
    )
    return RowFilter(filters or default or [])