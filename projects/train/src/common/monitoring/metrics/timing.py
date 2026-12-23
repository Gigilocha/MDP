# src/common/monitoring/timing.py
import time
from dataclasses import dataclass


'''
timing.py (Таймеры)

StepTimer: Считает tokens/sec и ETA (сглаженное среднее).

StageTimer: Считает общее время обучения.

count_dataset_tokens: Читает index.parquet и считает общее количество токенов.
'''


@dataclass
class StageTimerState:
    """Состояние таймера стадии — сохраняется в чекпоинт для resume."""
    total_elapsed_sec: float = 0.0
    last_tick_time: float | None = None


class StageTimer:
    """Считает суммарное время стадии. Переживает resume через state/load."""

    def __init__(self) -> None:
        self._state = StageTimerState()

    def start(self) -> None:
        """Вызывается один раз при старте стадии (или resume)."""
        self._state.last_tick_time = time.perf_counter()

    def tick(self) -> float:
        """Возвращает время с последнего tick и накапливает total_elapsed."""
        now = time.perf_counter()
        if self._state.last_tick_time is None:
            delta = 0.0
        else:
            delta = now - self._state.last_tick_time
        self._state.total_elapsed_sec += delta
        self._state.last_tick_time = now
        return delta

    @property
    def total_elapsed_sec(self) -> float:
        return self._state.total_elapsed_sec

    @property
    def total_elapsed_hours(self) -> float:
        return self._state.total_elapsed_sec / 3600.0

    def state(self) -> dict:
        return {
            "total_elapsed_sec": self._state.total_elapsed_sec,
            "last_tick_time": self._state.last_tick_time,
        }

    def load(self, state: dict) -> None:
        self._state = StageTimerState(
            total_elapsed_sec=state.get("total_elapsed_sec", 0.0),
            last_tick_time=state.get("last_tick_time"),
        )


class StepTimer:
    """EMA-таймер для tok/s, step/s и ETA."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self._ema_tokens_per_sec: float | None = None
        self._last_time: float | None = None
        self._total_tokens: int = 0

    def tick(self, tokens: int) -> dict[str, float]:
        """Возвращает текущие метрики скорости. Вызывается каждый шаг."""
        now = time.perf_counter()
        if self._last_time is None:
            self._last_time = now
            self._total_tokens += tokens
            return {}

        dt = now - self._last_time
        self._last_time = now
        self._total_tokens += tokens

        if dt <= 0:
            return {"perf/tokens": tokens}

        instant_tps = tokens / dt
        if self._ema_tokens_per_sec is None:
            self._ema_tokens_per_sec = instant_tps
        else:
            self._ema_tokens_per_sec = (
                self.alpha * instant_tps + (1 - self.alpha) * self._ema_tokens_per_sec
            )

        return {
            "perf/tokens_per_sec": self._ema_tokens_per_sec,
            "perf/steps_per_sec": 1.0 / dt,
            "perf/batch_time_sec": dt,
            "perf/tokens": tokens,
        }

    def eta_sec(self, total_tokens: int) -> float | None:
        """Оставшееся время в секундах, если есть EMA."""
        if self._ema_tokens_per_sec is None or self._ema_tokens_per_sec <= 0:
            return None
        remaining = total_tokens - self._total_tokens
        return remaining / self._ema_tokens_per_sec

    def eta_str(self, total_tokens: int) -> str:
        """Человекочитаемый ETA."""
        sec = self.eta_sec(total_tokens)
        if sec is None:
            return "ETA: --:--:--"
        h, rem = divmod(int(sec), 3600)
        m, s = divmod(rem, 60)
        return f"ETA: {h:02d}:{m:02d}:{s:02d}"

    @property
    def total_tokens(self) -> int:
        return self._total_tokens


def count_dataset_tokens(dataset_path) -> int:
    """Считает токены в датасете по index.parquet.

    dataset_path — путь к train/ или val/ директории.
    Ожидается, что index.parquet содержит колонку 'length' или 'num_tokens'.
    """
    import pandas as pd

    index_file = dataset_path / "index.parquet"
    if not index_file.exists():
        raise FileNotFoundError(f"Index file not found: {index_file}")

    df = pd.read_parquet(index_file)
    # Адаптируй под свою схему индекса
    if "length" in df.columns:
        return int(df["length"].sum())
    elif "num_tokens" in df.columns:
        return int(df["num_tokens"].sum())
    else:
        raise ValueError(f"Unknown index schema in {index_file}")