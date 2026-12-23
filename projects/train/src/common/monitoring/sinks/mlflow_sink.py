# src/common/monitoring/sinks/mlflow_sink.py
import os
import logging
from pathlib import Path
import mlflow

from common.monitoring.core.schema import StepEvent, EvalEvent, StageContext
from common.monitoring.sinks.base import MetricsSink
from common.settings.paths import PROJECT_ROOT


log = logging.getLogger(__name__)


class MLflowSink(MetricsSink):
    """Логирует в MLflow. Один ран на стадию."""

    name = "mlflow"

    def __init__(
        self,
        tracking_dir: Path | None = None,
        log_every_n_steps: int = 1,
        log_artifacts_on_finish: bool = True,
    ) -> None:
        self.tracking_dir = tracking_dir or (PROJECT_ROOT / "outputs" / "mlflow")
        self.log_every_n_steps = log_every_n_steps
        self.log_artifacts_on_finish = log_artifacts_on_finish
        self._run_id: str | None = None

    def start(self, ctx: StageContext) -> None:
        """Инициализация MLflow-рана."""
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        self.tracking_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri((self.tracking_dir / "mlruns").as_uri())

        mlflow.start_run(run_name=ctx.run_name)
        self._run_id = mlflow.active_run().info.run_id

        # Теги для идентификации стадии и resume
        tags = {
            "stage": ctx.stage,
            "config_hash": ctx.config_hash,
            "start_step": str(ctx.start_step),
            "total_steps": str(ctx.total_steps),
            **(ctx.tags or {}),
        }
        mlflow.set_tags(tags)

        if ctx.params:
            mlflow.log_params(ctx.params)

        log.info(f"MLflow run started: {ctx.run_name} (id={self._run_id})")

    def on_step(self, event: StepEvent) -> None:
        """Логирует шаг обучения."""
        if event.step % self.log_every_n_steps != 0:
            return

        # Преобразуем имена: train/loss → train_loss (для совместимости со старыми графиками)
        # Или оставляем как есть — реши сам. Пока оставлю как есть.
        metrics = {k.replace("/", "_"): v for k, v in event.metrics.items()}
        mlflow.log_metrics(metrics, step=event.step)

    def on_eval(self, event: EvalEvent) -> None:
        """Логирует валидацию."""
        metrics = {f"val_{k.replace('/', '_')}": v for k, v in event.metrics.items()}
        mlflow.log_metrics(metrics, step=event.step)

    def finish(self, ctx: StageContext) -> None:
        """Стадия завершена успешно — логируем артефакты и закрываем ран."""
        if self.log_artifacts_on_finish:
            self._log_artifacts(ctx)

        mlflow.end_run()
        log.info(f"MLflow run finished: {ctx.run_name}")

    def close(self) -> None:
        """Очистка ресурсов — вызывается всегда, даже при падении."""
        if mlflow.active_run() is not None:
            mlflow.end_run()

    def _log_artifacts(self, ctx: StageContext) -> None:
        """Логирует конфиги и логи как артефакты."""
        experiment_dir = PROJECT_ROOT / "outputs"

        # Конфиги (если есть)
        configs_dir = experiment_dir / "configs"
        if configs_dir.exists():
            mlflow.log_artifacts(str(configs_dir), artifact_path="configs")

        # Логи стадии
        logs_dir = experiment_dir / "logs"
        if logs_dir.exists():
            mlflow.log_artifacts(str(logs_dir), artifact_path="logs")