import torch
import torch.nn as nn
import torch.nn.functional as F


"""
Заметка:
    Микро-шаг обучения для SFT.
    
    Контракт batch (должен обеспечивать SFT-dataloader):
        - input_ids: [batch, seq_len]
        - labels: [batch, seq_len] — уже сдвинуты, -100 на промпте и паддинге
        - attention_mask: [batch, seq_len] — 1=реальный токен, 0=паддинг
"""


# 
IGNORE_INDEX = -100

def sft_train_step(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    grad_accum_steps: int = 1,
) -> tuple[float, dict[str, float]]:
    
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    attention_mask = batch["attention_mask"]

    device_type = "cuda" if input_ids.is_cuda else "cpu"
    
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
        # Модель сама построит causal+padding маску из attention_mask
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=IGNORE_INDEX,
        )

    # Делим на grad_accum_steps для корректного усреднения градиентов
    (loss / grad_accum_steps).backward()

    # Считаем количество токенов, участвующих в лоссе (не -100)
    num_tokens = (labels != IGNORE_INDEX).sum().item()
    
    metrics = {
        "tokens": num_tokens,
        "samples": input_ids.size(0),
    }
    
    return loss.item(), metrics