# sinks/console.py
import logging
from common.monitoring.core.schema import StepEvent, EvalEvent
from common.monitoring.sinks.base import MetricsSink


class ConsoleSink(MetricsSink):
    name = "console"

    def __init__(self, logger: logging.Logger, every_n_steps: int = 10,
                 keys: tuple[str, ...] = ("train/loss", "train/lr",
                                          "train/grad_norm", "perf/tokens_per_sec")):
        self.log = logger
        self.every = every_n_steps
        self.keys = keys

    def on_step(self, e: StepEvent) -> None:
        if e.step % self.every:
            return
        body = " | ".join(f"{k.split('/')[-1]}={e.metrics[k]:.4g}"
                          for k in self.keys if k in e.metrics)
        self.log.info("[%s] step %d | %s", e.stage, e.step, body)
        self.log.debug("[%s] step %d | full=%s", e.stage, e.step, e.metrics)

    def on_eval(self, e: EvalEvent) -> None:
        body = " | ".join(f"{k}={v:.4g}" for k, v in e.metrics.items())
        self.log.info("[%s] eval @%d (%s) | %s", e.stage, e.step, e.split, body)