# src/common/monitoring/__init__.py
import logging
from pathlib import Path
from common.monitoring.core.bus import MetricsBus
from common.monitoring.core.schema import StageContext
from common.monitoring.sinks.console import ConsoleSink
from common.monitoring.sinks.mlflow_sink import MLflowSink
from common.monitoring.sinks.manifest_sink import ManifestSink
from common.monitoring.sinks.progress import ProgressSink
from common.monitoring.metrics.timing import StepTimer


def build_monitoring(
    ctx: StageContext,
    output_dir: Path,
    step_timer: StepTimer,
    total_tokens: int | None,
    logger: logging.Logger | None = None,
    console_every_n: int = 10,
    mlflow_every_n: int = 10,
) -> MetricsBus:
    """
    Собирает все sinks в один MetricsBus.
    
    Args:
        ctx: StageContext с информацией о стадии
        output_dir: корневая директория outputs
        step_timer: StepTimer для ETA
        total_tokens: общее количество токенов в датасете
        logger: логгер (если None, создаётся новый)
        console_every_n: как часто логировать в консоль
        mlflow_every_n: как часто логировать в MLflow
    
    Returns:
        MetricsBus со всеми sinks
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    sinks = [
        ConsoleSink(logger, every_n_steps=console_every_n),
        MLflowSink(log_every_n_steps=mlflow_every_n),
        ManifestSink(output_dir),
        ProgressSink(step_timer, total_tokens),
    ]
    
    return MetricsBus(ctx, sinks)