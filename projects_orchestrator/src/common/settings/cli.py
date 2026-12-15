import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="ML Projects Orchestrator")
    
    parser.add_argument(
        "--experiment", 
        type=str, 
        required=True, 
        help="Имя эксперимента (например, experiment_1)"
    )
    parser.add_argument(
        "--run", 
        type=int, 
        default=1, 
        help="Номер запуска (например, 1)"
    )
    parser.add_argument(
        "--stage", 
        type=str, 
        default=None, 
        help="Запустить только конкретную стадию (pt, sft, alignment). Если не указано — запускаются все стадии из YAML."
    )
    parser.add_argument(
        "--force", 
        action="store_true", 
        help="Игнорировать идемпотентность и запустить заново"
    )
    
    return parser.parse_args()