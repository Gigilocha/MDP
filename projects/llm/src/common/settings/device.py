import os
import torch
import torch.distributed as dist


# --- Обучение на одной видеокарте ---
# Определение устройства.
def resolve_device(requested: str = "auto") -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        print("⚠️  Запрошен device=cuda, но CUDA недоступна. Использую cpu.")
        return "cpu"

    return requested


# Человеко-читаемая информация об устройстве — для логов при старте обучения
def get_device_info(device: str) -> str:
    if device == "cuda":
        idx = torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        total_mem_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        capability = torch.cuda.get_device_capability(idx)
        return f"cuda:{idx} ({name}, {total_mem_gb:.1f} GB, compute capability {capability[0]}.{capability[1]})"

    return "cpu"


# --- Распределенное обучение (Distributed) (задел на будущее, активируется только под torchrun) ---
# Запущено ли обучение под torchrun (RANK/WORLD_SIZE в окружении)
def is_distributed() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def get_rank() -> int:
    return int(os.environ.get("RANK", 0))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", 1))


def is_main_process() -> bool:
    return get_rank() == 0


# Инициализация process group. backend="nccl" для GPU (быстрый, но только CUDA),
def setup_distributed(backend: str | None = None) -> str:
    if not is_distributed():
        raise RuntimeError("setup_distributed() вызван без torchrun (нет RANK/WORLD_SIZE в окружении)")

    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"

    dist.init_process_group(backend=backend)

    local_rank = get_local_rank()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return f"cuda:{local_rank}"

    return "cpu"


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()