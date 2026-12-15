from pathlib import Path
import json
from common.monitoring.manifests.orchestrator_manifest import OrchestratorManifest


def save_manifest(manifest: OrchestratorManifest, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / "orchestrator_manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, ensure_ascii=False)
    print(f"Манифест оркестратора сохранен: {path}")