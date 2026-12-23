from common.settings import get_config
from common.settings.path import PROJECT_ROOT, AI_PROJECT_ROOT
from common.settings.cli import parse_args
from orchestrator.runner import run_project
from orchestrator.validator import get_config_hash, should_skip_project
from common.monitoring.manifests.orchestrator_manifest import OrchestratorManifest, StageRunInfo, ProjectRunInfo
from common.monitoring.manifests.writer import save_manifest
import time

def main():
    args = parse_args()
    config = get_config(args.experiment) 
    
    dump_dir = AI_PROJECT_ROOT / "dump" / args.experiment / f"run_{args.run}"
    exp_dir = AI_PROJECT_ROOT / "experiments" / args.experiment / f"run_{args.run}"
    
    exp_dir.mkdir(parents=True, exist_ok=True)
    dump_dir.mkdir(parents=True, exist_ok=True)
    
    config_hash = get_config_hash(config.orch)
    
    stages_info = []
    t0 = time.perf_counter()
    
    for stage_cfg in config.orch.pipeline:
        if args.stage and stage_cfg.stage != args.stage:
            continue
            
        stage_start = time.perf_counter()
        projects_info = []
        
        for project in stage_cfg.projects:
            # Проверка идемпотентности
            if not args.force and should_skip_project(project.name, stage_cfg.stage, exp_dir, config_hash):
                print(f"  ⏭ {project.name} уже выполнен (пропуск).")
                continue
                
            result = run_project(project, stage_cfg.stage, exp_dir, dump_dir)
            projects_info.append(ProjectRunInfo(
                name=project.name, 
                status=result["status"], 
                duration_sec=result["duration"]
            ))
            
            if result["status"] == "failed":
                break
                
        stage_time = time.perf_counter() - stage_start
        stages_info.append(StageRunInfo(
            stage=stage_cfg.stage,
            status="completed" if all(p.status == "completed" for p in projects_info) else "failed",
            duration_sec=round(stage_time, 2),
            projects=projects_info
        ))
        
        if any(p.status == "failed" for p in projects_info):
            break

    total_time = time.perf_counter() - t0
    
    manifest = OrchestratorManifest(
        experiment=args.experiment,
        run=f"run_{args.run}",
        config_hash=config_hash,
        total_duration_sec=round(total_time, 2),
        stages=stages_info
    )
    save_manifest(manifest, exp_dir)
    print(f"\n=== Пайплайн завершен за {total_time:.1f} сек ===")

if __name__ == "__main__":
    main()