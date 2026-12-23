# projects_orchestrator

Lightweight runner for experiment YAML files under `experiments/<name>/configs/`.

Run from the monorepo root:

```bash
uv run --project projects_orchestrator python projects_orchestrator/scripts/main.py \
  --experiment experiment_0_test --run 1 --dry-run
```
