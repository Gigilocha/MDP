import torch

def apply_repetition_penalty(logits, ids, penalty):
    if penalty == 1.0:
        return logits
    uniq = torch.unique(ids)
    scores = logits[0, uniq]
    logits[0, uniq] = torch.where(scores > 0, scores / penalty, scores * penalty)
    return logits

def apply_freq_presence_penalty(logits, ids, freq_pen, pres_pen):
    if freq_pen == 0.0 and pres_pen == 0.0:
        return logits
    uniq, counts = torch.unique(ids, return_counts=True)
    counts = counts.to(logits.dtype)
    logits[0, uniq] -= freq_pen * counts + pres_pen * (counts > 0).to(logits.dtype)
    return logits

def apply_top_k(logits, k):
    if k <= 0:
        return logits
    k = min(k, logits.size(-1))
    thresh = torch.topk(logits, k, dim=-1).values[:, -1, None]
    return logits.masked_fill(logits < thresh, float("-inf"))

def apply_top_p(logits, p):
    if p >= 1.0:
        return logits
    sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = (cum - probs) > p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.empty_like(logits).scatter_(1, idx, sorted_logits)