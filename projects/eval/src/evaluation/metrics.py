import torch
import math
import numpy as np
from pathlib import Path
from common.monitoring.logger import get_logger

logger = get_logger(__name__)

@torch.no_grad()
def compute_perplexity(
    model,
    val_bin_path: str | Path,
    context_length: int,
    batch_size: int = 4,
    device: str = "cuda",
    max_batches: int | None = None,
) -> float:
    """
    Считает Perplexity на валидационном сете (val.bin).
    """
    logger.info("Подсчет Perplexity на %s...", val_bin_path)
    
    data = np.memmap(val_bin_path, dtype=np.int16, mode='r')
    num_windows = len(data) // context_length
    
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    num_to_process = num_windows if max_batches is None else min(num_windows, max_batches * batch_size)
    
    for i in range(0, num_to_process, batch_size):
        batch_windows = []
        for j in range(batch_size):
            if i + j >= num_to_process:
                break
            start = (i + j) * context_length
            end = start + context_length
            batch_windows.append(data[start:end])
            
        if not batch_windows:
            break
            
        input_ids = torch.tensor(np.array(batch_windows), dtype=torch.long).to(device)
        
        labels = input_ids.clone()
        labels[:, :-1] = input_ids[:, 1:]
        labels[:, -1] = -100
        
        logits = model(input_ids)
        
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction='sum')
        loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
        
        total_loss += loss.item()
        total_tokens += (labels != -100).sum().item()
        
        if i % (batch_size * 10) == 0:
            logger.info("  Обработано окон: %d / %d", i, num_to_process)
            
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    perplexity = math.exp(avg_loss)
    
    logger.info("  Средний Loss: %.4f, Perplexity: %.2f", avg_loss, perplexity)
    model.train() # Возвращаем модель в режим обучения
    return perplexity