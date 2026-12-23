# src/common/monitoring/sinks/progress.py
from tqdm import tqdm
from common.monitoring.core.schema import StepEvent, EvalEvent, StageContext
from common.monitoring.sinks.base import MetricsSink
from common.monitoring.metrics.timing import StepTimer


class ProgressSink(MetricsSink):
    """tqdm с ETA по токенам и постфиксом метрик."""

    name = "progress"

    def __init__(
        self,
        step_timer: StepTimer,
        total_tokens: int | None,
        postfix_keys: tuple[str, ...] = (
            "train/loss", "train/lr", "perf/tokens_per_sec",
        ),
    ) -> None:
        self.step_timer = step_timer
        self.total_tokens = total_tokens
        self.postfix_keys = postfix_keys
        self._pbar: tqdm | None = None

    def start(self, ctx: StageContext) -> None:
        self._pbar = tqdm(
            total=ctx.total_steps,
            initial=ctx.start_step,
            desc=f"[{ctx.stage.upper()}]",
            unit="step",
            dynamic_ncols=True,
        )
        if self.total_tokens is not None:
            self._pbar.set_postfix_str(self.step_timer.eta_str(self.total_tokens))

    def on_step(self, event: StepEvent) -> None:
        if self._pbar is None:
            return
        # tqdm сам считает шаги через update(), но мы знаем абсолютный step
        self._pbar.update(event.step - self._pbar.n)
        # Постфикс с метриками
        postfix = {
            k.split("/")[-1]: f"{v:.4g}"
            for k, v in event.metrics.items()
            if k in self.postfix_keys
        }
        self._pbar.set_postfix(postfix)
        # ETA
        if self.total_tokens is not None:
            self._pbar.set_postfix_str(self.step_timer.eta_str(self.total_tokens))

    def on_eval(self, event: EvalEvent) -> None:
        if self._pbar is None:
            return
        self._pbar.write(f"  eval @step {event.step}: "
                         + ", ".join(f"{k}={v:.4g}" for k, v in event.metrics.items()))

    def close(self) -> None:
        if self._pbar is not None:
            self._pbar.close()