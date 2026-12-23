import torch
import torch.nn as nn
import torch.nn.functional as F


"""
Заметка:
    Шаг оценки для SFT.
    Возвращает (loss, metrics) для единообразия с train_step, 
    хотя в loop.py для eval мы обычно используем только loss.
"""


IGNORE_INDEX = -100

@torch.no_grad()
def sft_eval_step(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
) -> tuple[float, dict[str, float]]:
    
    model.eval()
    
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    attention_mask = batch["attention_mask"]

    device_type = "cuda" if input_ids.is_cuda else "cpu"
    
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=IGNORE_INDEX,
        )

    # Обязательно возвращаем модель в train-режим
    model.train()
    
    num_tokens = (labels != IGNORE_INDEX).sum().item()
    metrics = {
        "tokens": num_tokens,
        "samples": input_ids.size(0),
    }
    
    return loss.item(), metrics