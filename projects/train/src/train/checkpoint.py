from pathlib import Path
import torch
import torch.nn as nn
from common.monitoring.logger import get_logger

logger = get_logger(__name__)


"""
Заметка:

"""


# Сохранение чекпоинта
def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    loss: float,
    checkpoint_dir: Path,
    is_best: bool = False,          
) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }

    # Обычный чекпоинт с номером шага
    torch.save(checkpoint, checkpoint_dir / f"checkpoint_step_{step}.pt")

    # Если это лучший — сохраняем отдельно как checkpoint_best.pt
    if is_best:
        torch.save(checkpoint, checkpoint_dir / "checkpoint_best.pt")
        logger.info("🏆 Сохранен лучший чекпоинт (шаг %d, loss=%.4f)", step, loss)


# Загрузка чекпоинта
def load_checkpoint(
    checkpoint_dir: Path,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: str | torch.device = "cpu",
):
    checkpoint = torch.load(checkpoint_dir / f"checkpoint_step_{step}.pt", map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


# Поиск последнего чекпоинта
def find_latest_checkpoint(checkpoint_dir: Path) -> int | None:
    if not checkpoint_dir.exists():
        return None

    checkpoint_files = list(checkpoint_dir.glob("checkpoint_step_*.pt"))
    if not checkpoint_files:
        return None

    steps = [int(p.stem.split("_")[-1]) for p in checkpoint_files]
    return max(steps)


# Возвращает путь к лучшему чекпоинту (checkpoint_best.pt), если он есть.
def find_best_checkpoint(checkpoint_dir: Path) -> Path | None:
    best_path = checkpoint_dir / "checkpoint_best.pt"
    return best_path if best_path.exists() else None


# Удаляет старые чекпоинты, оставляя keep_last последних (по номеру шага).
def cleanup_old_checkpoints(checkpoint_dir: Path, keep_last: int = 10) -> None:
    if not checkpoint_dir.exists():
        return

    checkpoints = sorted(
        checkpoint_dir.glob("checkpoint_step_*.pt"),
        key=lambda p: int(p.stem.split("_")[-1])
    )

    if len(checkpoints) > keep_last:
        for ckpt in checkpoints[:-keep_last]:
            ckpt.unlink()
            logger.info("Удален старый чекпоинт: %s", ckpt.name)