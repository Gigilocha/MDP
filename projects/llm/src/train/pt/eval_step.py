import torch
import torch.nn as nn
import torch.nn.functional as F


"""
Заметка:
    Шаг оценки для PT.
"""


@torch.no_grad()
def eval_step(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
) -> float:
    
    model.eval()
    
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    document_ids = batch["document_ids"]
    
    device_type = "cuda" if input_ids.is_cuda else "cpu"
    
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
        logits = model(input_ids=input_ids, document_ids=document_ids)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
        )
    
    model.train()
    return loss.item()