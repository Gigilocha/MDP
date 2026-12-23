"""GRPO: несколько ответов на задачу, награда — прошла проверку или нет.

Преимущество считается внутри группы, KL к замороженной модели предыдущей стадии
не даёт политике разучиться языку ради награды.
"""
import torch
import torch.nn.functional as F

from model_core.generation import is_correct, sample


def rlvr_train_step(model, ref_model, task, tokenizer, cfg, max_len: int, device: str):
    stop = {tokenizer.convert_tokens_to_ids("<|assistant_end|>"), tokenizer.eos_token_id}
    tokens, generated = sample(model, task["prompt_ids"], cfg.group_size, cfg.max_new_tokens,
                               max_len, stop, cfg.temperature, device)
    start = len(task["prompt_ids"])
    rewards = torch.tensor([
        float(is_correct(
            tokenizer.decode(row[start:][mask[start:]].tolist(), skip_special_tokens=True),
            task["answer"],
        ))
        for row, mask in zip(tokens, generated)
    ], device=device)
    spread = rewards.std()
    advantage = (rewards - rewards.mean()) / spread if spread > 0 else torch.zeros_like(rewards)

    inputs, targets, valid = tokens[:, :-1], tokens[:, 1:], generated[:, 1:]

    def logprobs(net):
        all_probs = F.log_softmax(net(inputs).float(), dim=-1)
        return all_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)

    policy = logprobs(model)
    with torch.no_grad():
        reference = logprobs(ref_model)
    length = valid.sum(1).clamp(min=1)
    mean_logprob = (policy * valid).sum(1) / length
    drift = ((policy - reference) * valid).sum(1) / length
    loss = -(advantage * mean_logprob).mean() + cfg.beta * (drift.detach() * mean_logprob).mean()
    (loss / cfg.gradient_accumulation_steps).backward()
    return loss.item(), {"tokens": int(valid.sum()), "reward": rewards.mean().item()}
