# src/common/monitoring/probes.py
import torch
import psutil
from typing import Optional


def probe_gradients_fast(model: torch.nn.Module) -> dict[str, float]:
    """Только общая норма градиента — O(1) по числу параметров.

    Использует ту же реализацию, что и torch.nn.utils.clip_grad_norm_,
    но с max_norm=inf, чтобы НЕ модифицировать градиенты.
    """
    total_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=float("inf")
    )
    return {"train/grad_norm": total_norm.item()}


def probe_gradients_detailed(model: torch.nn.Module) -> dict[str, float]:
    """Полная статистика по слоям — O(N параметров).

    Вызывай раз в 50-100 шагов, иначе для больших моделей
    это будет ощутимый оверхед (1-100 мс на шаг).
    """
    grad_norms = []
    for param in model.parameters():
        if param.grad is not None:
            grad_norms.append(param.grad.norm().item())

    if not grad_norms:
        return {}

    return {
        "train/grad_norm_avg": sum(grad_norms) / len(grad_norms),
        "train/grad_norm_max": max(grad_norms),
        "train/grad_norm_min": min(grad_norms),
        "train/grad_norm_std": (
            (sum((g - sum(grad_norms)/len(grad_norms))**2 for g in grad_norms) / len(grad_norms)) ** 0.5
        ),
    }


def probe_memory(tag: str = "") -> dict[str, float]:
    """VRAM + RAM в гигабайтах."""
    metrics = {}

    if torch.cuda.is_available():
        metrics.update({
            "system/vram_allocated_gb": torch.cuda.memory_allocated(0) / 1024**3,
            "system/vram_reserved_gb": torch.cuda.memory_reserved(0) / 1024**3,
            "system/vram_max_gb": torch.cuda.max_memory_allocated(0) / 1024**3,
        })

    ram = psutil.virtual_memory()
    metrics.update({
        "system/ram_used_gb": ram.used / 1024**3,
        "system/ram_total_gb": ram.total / 1024**3,
        "system/ram_percent": ram.percent,
    })

    return metrics


def probe_model_params(model: torch.nn.Module) -> dict[str, int | float]:
    """Количество параметров модели — для StageContext.params."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "model_size_mb": total * 4 / 1024**2,
    }