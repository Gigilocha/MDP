# src/common/monitoring/sinks/manifest_sink.py
import logging
from pathlib import Path

from common.monitoring.core.schema import StepEvent, EvalEvent, StageContext
from common.monitoring.sinks.base import MetricsSink
from common.monitoring.metrics.aggregators import MetricAccumulator
from common.monitoring.manifests.writer import atomic_write_json
from common.monitoring.manifests.stages.pt import PTManifest 
from common.monitoring.manifests.stages.sft import SFTManifest
from common.monitoring.manifests.stages.rlft import RLFTManifest

log = logging.getLogger(__name__)

MANIFEST_CLASSES = {
    "pt": PTManifest,
    "sft": SFTManifest,
    "rlft": RLFTManifest,
}


class ManifestSink(MetricsSink):
    """Собирает метрики в MetricAccumulator и пишет манифест ТОЛЬКО в finish().

    Это ключевое свойство: если стадия не доучилась до конца (Ctrl+C, OOM),
    finish() не вызовется → манифеста нет → при следующем запуске skip не сработает,
    пойдёт resume с последнего чекпоинта.
    """

    name = "manifest"

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.accumulator = MetricAccumulator()
        self._ctx: StageContext | None = None

    def start(self, ctx: StageContext) -> None:
        self._ctx = ctx

    def on_step(self, event: StepEvent) -> None:
        self.accumulator.update(event.metrics, weight=event.weight)

    def on_eval(self, event: EvalEvent) -> None:
        # eval-метрики тоже накапливаем, но с отдельным префиксом
        self.accumulator.update({f"val/{k}": v for k, v in event.metrics.items()})

    def finish(self, ctx: StageContext) -> None:
        """Единственное место, где пишется манифест."""
        manifest_cls = MANIFEST_CLASSES[ctx.stage]
        snapshot = self.accumulator.snapshot()

        # Собираем данные для манифеста
        data = {
            "stage": ctx.stage,
            "config_hash": ctx.config_hash,
            "dataset_path": ctx.params.get("dataset_path", ""),
            "batch_size": ctx.params.get("batch_size", 0),
            "learning_rate": ctx.params.get("learning_rate", 0.0),
            "gradient_accumulation_steps": ctx.params.get("gradient_accumulation_steps", 1),
            "total_steps": ctx.total_steps,
            "total_tokens": int(snapshot.get("train/tokens/total", 0)),
            "total_samples": int(snapshot.get("train/samples/total", 0)),
            "avg_loss": snapshot.get("train/loss/avg"),
            "final_loss": snapshot.get("train/loss/final"),
            "avg_gradient_norm": snapshot.get("train/grad_norm/avg"),
            # duration_hours заполняется снаружи из StageTimer
        }

        # Добавляем stage-specific поля
        for key, value in ctx.params.items():
            if key in manifest_cls.model_fields and key not in data:
                data[key] = value

        manifest = manifest_cls(**data)

        # Атомарная запись
        manifest_path = self.output_dir / "manifests" / f"{ctx.stage}.json"
        atomic_write_json(manifest_path, manifest)
        log.info(f"✅ Manifest written: {manifest_path}")

    def state(self) -> dict:
        """Для сохранения в чекпоинт."""
        return {"accumulator": self.accumulator.state()}

    def load_state(self, state: dict) -> None:
        """Для восстановления из чекпоинта при resume."""
        if "accumulator" in state:
            self.accumulator.load(state["accumulator"])