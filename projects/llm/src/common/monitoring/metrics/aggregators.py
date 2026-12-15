from abc import ABC, abstractmethod
from fnmatch import fnmatch


'''
aggregators.py (Агрегаторы)

Что делает: Считает средние, суммы, максимумы. Нужен для ManifestSink, чтобы посчитать avg_loss за всё время обучения.

Роль: Математика для манифеста.
'''


class Agg(ABC):
    suffix: str = ""

    @abstractmethod
    def update(self, value: float, weight: float = 1.0) -> None: ...

    @abstractmethod
    def value(self) -> float | None: ...

    @abstractmethod
    def state(self) -> dict: ...

    @abstractmethod
    def load(self, state: dict) -> None: ...


class Sum(Agg):
    suffix = "total"
    def __init__(self) -> None: self._v = 0.0
    def update(self, value, weight=1.0): self._v += value
    def value(self): return self._v
    def state(self): return {"v": self._v}
    def load(self, s): self._v = s["v"]


# Взвешенное среднее. weight = токены/сэмплы шага.
class Mean(Agg):
    suffix = "avg"
    def __init__(self) -> None:
        self._sum = 0.0
        self._w = 0.0
    def update(self, value, weight=1.0):
        self._sum += value * weight
        self._w += weight
    def value(self): return self._sum / self._w if self._w else None
    def state(self): return {"sum": self._sum, "w": self._w}
    def load(self, s): self._sum, self._w = s["sum"], s["w"]


class Max(Agg):
    suffix = "max"
    def __init__(self) -> None: self._v: float | None = None
    def update(self, value, weight=1.0):
        self._v = value if self._v is None else max(self._v, value)
    def value(self): return self._v
    def state(self): return {"v": self._v}
    def load(self, s): self._v = s["v"]


class Min(Agg):
    suffix = "min"
    def __init__(self) -> None: self._v: float | None = None
    def update(self, value, weight=1.0):
        self._v = value if self._v is None else min(self._v, value)
    def value(self): return self._v
    def state(self): return {"v": self._v}
    def load(self, s): self._v = s["v"]


class Last(Agg):
    suffix = "final"
    def __init__(self) -> None: self._v: float | None = None
    def update(self, value, weight=1.0): self._v = value
    def value(self): return self._v
    def state(self): return {"v": self._v}
    def load(self, s): self._v = s["v"]


# Первое совпадение выигрывает; "*" — фолбэк.
DEFAULT_RULES: dict[str, type[Agg]] = {
    "train/tokens":      Sum,
    "train/samples":     Sum,
    "train/loss":        Mean,
    "train/grad_norm":   Mean,
    "train/lr":          Last,
    "system/vram_*":     Max,
    "system/ram_*":      Max,
    "perf/*":            Mean,
    "val/*":             Last,
    "*":                 Mean,
}


# Держит по агрегатору на метрику. Правила — по имени.
class MetricAccumulator:
    def __init__(self, rules: dict[str, type[Agg]] | None = None) -> None:
        self.rules = {**DEFAULT_RULES, **(rules or {})}
        self._aggs: dict[str, Agg] = {}
        self._cache: dict[str, type[Agg]] = {}

    def _cls_for(self, key: str) -> type[Agg]:
        if key in self._cache:
            return self._cache[key]
        cls = self.rules.get(key)
        if cls is None:
            # конкретные паттерны раньше "*", длинные раньше коротких
            patterns = sorted(
                (p for p in self.rules if p != "*" and fnmatch(key, p)),
                key=len, reverse=True,
            )
            cls = self.rules[patterns[0]] if patterns else self.rules["*"]
        self._cache[key] = cls
        return cls

    def update(self, metrics: dict[str, float], weight: float = 1.0) -> None:
        for key, v in metrics.items():
            if v is None:
                continue
            agg = self._aggs.get(key)
            if agg is None:
                agg = self._aggs[key] = self._cls_for(key)()
            # weight имеет смысл только для Mean, остальные его игнорят
            agg.update(float(v), weight)

    # {'train/loss': ...} → {'train/loss/avg': ..., 'train/tokens/total': ...}
    def snapshot(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, agg in self._aggs.items():
            v = agg.value()
            if v is not None:
                out[f"{key}/{agg.suffix}"] = v
        return out

    def state(self) -> dict:
        return {k: {"cls": type(a).__name__, **a.state()} for k, a in self._aggs.items()}

    def load(self, state: dict) -> None:
        registry = {c.__name__: c for c in (Sum, Mean, Max, Min, Last)}
        for key, s in state.items():
            cls = registry.get(s.get("cls", ""))
            if cls is None:
                continue
            agg = self._aggs[key] = cls()
            agg.load({k: v for k, v in s.items() if k != "cls"})