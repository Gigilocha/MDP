# sinks/base.py
from abc import ABC
from common.monitoring.core.schema import StepEvent, EvalEvent, StageContext


# Все методы — no-op по умолчанию: наследник переопределяет только нужное.
class MetricsSink(ABC):
    name: str = "sink"

    def start(self, ctx: StageContext) -> None: pass
    def on_step(self, event: StepEvent) -> None: pass
    def on_eval(self, event: EvalEvent) -> None: pass
    def finish(self, ctx: StageContext) -> None: pass   # стадия доучена успешно
    def close(self) -> None: pass                      # всегда, даже при падении