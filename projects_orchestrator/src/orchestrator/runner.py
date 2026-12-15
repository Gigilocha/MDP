import os
import subprocess
import time
from pathlib import Path

from common.settings.path import AI_PROJECT_ROOT 

def prepare_env_vars(project_cfg, stage: str, exp_dir: Path, dump_dir: Path) -> dict:
    """Формирует переменные окружения для конкретного проекта."""
    env_vars = os.environ.copy()
    env_vars["STAGE"] = stage
    env_vars["EXPERIMENT"] = exp_dir.parent.name
    
    # 1. Конфиги (общие для всех)
    for key, path_str in project_cfg.configs.items():
        env_key = key.upper()
        if env_key == "MODEL_CONFIG":
            env_key = "MODEL_CONFIG_PATH"
        elif env_key == "TRAINING_CONFIG":
            env_key = "TRAINING_CONFIG_PATH"
            
        resolved = str(path_str).replace("{experiment}", exp_dir.parent.name).replace("{stage}", stage)
        env_vars[env_key] = str(AI_PROJECT_ROOT / resolved)
        
    # 2. Пути для конкретных проектов
    name = project_cfg.name
    
    # Общие для всех пути (логи и манифесты)
    # Логи проекта (например, dump/.../pt/data_for_llm/logs)
    env_vars["LOGS_DIR"] = str(dump_dir / stage / name / "logs")
    # Манифесты проекта (например, experiments/.../manifests/pt/data_for_llm)
    env_vars["MANIFESTS_DIR"] = str(exp_dir / "manifests" / stage / name)
    env_vars["STAGES_MANIFESTS_DIR"] = str(exp_dir / "manifests" / stage / name) # Для совместимости
    
    if name == "data_for_llm":
        env_vars["OUTPUT_DIR"] = str(dump_dir / stage / "data_for_llm")
        
    elif name == "llm":
        env_vars["INPUT_DIR"] = str(dump_dir / stage / "data_for_llm")
        env_vars["OUTPUT_DIR"] = str(dump_dir / stage / "llm")
        env_vars["MODEL_ASSEMBLY_DIR"] = str(exp_dir / "models" / stage)
        
    elif name == "eval_llm":
        env_vars["MODEL_DIR"] = str(exp_dir / "models" / stage)
        # Логи для eval пишем в его папку
        env_vars["LOG_DIR"] = str(dump_dir / stage / name / "logs")
        
    return env_vars

def run_project(project_cfg, stage: str, exp_dir: Path, dump_dir: Path):
    """Запускает скрипт проекта. Возвращает статус и время."""
    name = project_cfg.name
    # Путь к проекту теперь тоже от корня AI_project
    path = AI_PROJECT_ROOT / "projects" / name
    
    print(f"  -> Запуск: {name} (стадия: {stage})")
    env_vars = prepare_env_vars(project_cfg, stage, exp_dir, dump_dir)
    
    # Ищем скрипт запуска (pipeline.py или main.py)
    script = path / "scripts" / "pipeline.py"
    if not script.exists():
        script = path / "scripts" / "main.py"
        
    if not script.exists():
        print(f"  ✗ Не найден скрипт запуска в {path}/scripts/")
        return {"status": "failed", "duration": 0.0}
        
    cmd = ["uv", "run", str(script), "--stage", stage]
    
    t0 = time.perf_counter()
    status = "completed"
    
    try:
        # Убрали check=True, чтобы видеть логи в реальном времени
        result = subprocess.run(cmd, cwd=path, env=env_vars)
        if result.returncode != 0:
            print(f"  ✗ Ошибка в {name} (код {result.returncode}).")
            status = "failed"
        else:
            print(f"  ✓ {name} завершен.")
    except Exception as e:
        print(f"  ✗ Ошибка в {name}: {e}")
        status = "failed"
        
    elapsed = time.perf_counter() - t0
    return {"status": status, "duration": round(elapsed, 2)}