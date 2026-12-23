# bus.py
import logging
from common.monitoring.core.schema import StepEvent, EvalEvent, StageContext
from common.monitoring.sinks.base import MetricsSink

log = logging.getLogger(__name__)


'''
bus.py (Шина событий)

Что делает: Принимает событие (например, log_step) и рассылает его всем подписчикам (sinks).

Фича: Умеет отключать «сломанные» подписчики (если один упал 5 раз, шина перестает ему отправлять данные, чтобы не уронить всё обучение).

Роль: Центральный диспетчер.
'''


class MetricsBus:
    """Единственная точка входа из тренировочного цикла.

    Изоляция ошибок обязательна: упавший MLflow не должен ронять
    трёхдневное обучение. Sink, который сбоит подряд, отключается.
    """
    MAX_FAILURES = 5

    def __init__(self, ctx: StageContext, sinks: list[MetricsSink]) -> None:
        self.ctx = ctx
        self.sinks = sinks
        self._failures: dict[str, int] = {}
        self._dead: set[str] = set()

    def _dispatch(self, method: str, *args) -> None:
        for sink in self.sinks:
            if sink.name in self._dead:
                continue
            try:
                getattr(sink, method)(*args)
                self._failures[sink.name] = 0
            except Exception as e:
                n = self._failures[sink.name] = self._failures.get(sink.name, 0) + 1
                log.warning("sink %s.%s упал (%d/%d): %s",
                            sink.name, method, n, self.MAX_FAILURES, e)
                if n >= self.MAX_FAILURES:
                    self._dead.add(sink.name)
                    log.error("sink %s отключён до конца стадии", sink.name)

    def start(self) -> None:
        self._dispatch("start", self.ctx)

    def log_step(self, step: int, weight: float = 1.0, **metrics: float) -> None:
        self._dispatch("on_step", StepEvent(self.ctx.stage, step, metrics, weight))

    def log_eval(self, step: int, split: str = "val", **metrics: float) -> None:
        self._dispatch("on_eval", EvalEvent(self.ctx.stage, step, metrics, split))

    def finish(self) -> None:
        """Только здесь манифест получает право записаться на диск."""
        self._dispatch("finish", self.ctx)

    def close(self) -> None:
        self._dispatch("close")