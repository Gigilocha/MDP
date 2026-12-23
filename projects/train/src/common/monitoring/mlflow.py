import mlflow
from pathlib import Path


def setup_mlflow(env, config, run_name, stage="pt"):
    """Инициализация MLflow в папке, переданной оркестратором."""
    
    # Берем путь из env (оркестратор передал MLFLOW_DIR)
    mlflow_dir = env.mlflow_dir
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    
    # Используем sqlite в папке mlflow_dir
    db_path = (mlflow_dir / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    
    mlflow.start_run(run_name=run_name)
    mlflow.set_tags({"stage": stage})
    # Базовые параметры модели и обучения
    params = {
        "hidden_size": config.model.model.hidden_size,
        "num_layers": config.model.model.num_layers,
        "vocab_size": config.model.model.vocab_size,
        "max_len": config.training.max_len,
        "batch_size": config.training.batch_size,
        "learning_rate": config.training.learning_rate,
    }
    
    # Добавляем параметры оптимизатора (muon_lr и т.д.)
    if hasattr(config.training, "optimizer") and config.training.optimizer:
        for k, v in config.training.optimizer.params.items():
            params[f"opt_{k}"] = v
    
    mlflow.log_params(params)