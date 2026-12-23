import time
import torch
from train.lr_schedule import get_lr


def run_training_loop(
    *,
    start_step: int,
    max_steps: int,
    warmup_steps: int,
    learning_rate: float,
    min_learning_rate: float,
    grad_clip_norm: float,
    checkpoint_interval: int,
    eval_interval: int,
    grad_accum_steps: int,
    optimizer,
    model_for_clip: torch.nn.Module,
    micro_step,
    on_step,
    checkpoint_fn,
    eval_fn=None,
    early_stopping_patience: int | None = None,
) -> dict:
    
    total_tokens_processed = 0
    last_loss = 0.0
    best_val_loss = float("inf")
    no_improve = 0
    last_step = start_step
    
    for step in range(start_step, max_steps):
        last_step = step
        start_time = time.time()
        
        # 1. LR Schedule
        lr = get_lr(
            step=step, warmup_steps=warmup_steps, max_steps=max_steps,
            learning_rate=learning_rate, min_learning_rate=min_learning_rate,
        )
        lr_scale = lr / learning_rate
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_scale
        
        # 2. Накопление градиентов
        optimizer.zero_grad()
        accumulated_loss = 0.0
        accumulated_metrics = {}
        
        for _ in range(grad_accum_steps):
            loss, metrics = micro_step()
            accumulated_loss += loss
            for k, v in metrics.items():
                accumulated_metrics[k] = accumulated_metrics.get(k, 0.0) + v
        
        avg_loss = accumulated_loss / grad_accum_steps
        avg_metrics = {k: v / grad_accum_steps for k, v in accumulated_metrics.items()}
        
        last_loss = avg_loss
        total_tokens_processed += int(avg_metrics.get("tokens", 0))
        
        # 3. Clip и Step
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model_for_clip.parameters(), max_norm=grad_clip_norm
        )
        optimizer.step()
        
        elapsed = time.time() - start_time
        
        # 4. Логирование
        on_step(step, avg_loss, lr, grad_norm.item(), elapsed, avg_metrics)
        
        # 5. Чекпоинты и Eval
        if step % checkpoint_interval == 0 and step > 0:
            checkpoint_fn(step, avg_loss)
        
        if eval_fn is not None and step % eval_interval == 0 and step > 0:
            val_loss = eval_fn(step)
            
            # Best checkpoint (сохраняем отдельно при улучшении)
            if val_loss is not None and val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
                checkpoint_fn(step, val_loss, is_best=True)
            elif early_stopping_patience is not None:
                no_improve += 1
                if no_improve >= early_stopping_patience:
                    print(f"Early stopping: val_loss не улучшается {no_improve} раз.")
                    break
            
    return {
        "total_tokens": total_tokens_processed,
        "final_loss": last_loss,
        "total_steps": last_step + 1,
        "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
    }