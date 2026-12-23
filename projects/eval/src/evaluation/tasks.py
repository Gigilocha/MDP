"""Метрики на собственных val-данных стадии и на QA-бенчмарках."""
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model_core.generation import is_correct, sample


def _stops(tokenizer) -> set[int]:
    return {tokenizer.convert_tokens_to_ids("<|assistant_end|>"), tokenizer.eos_token_id}


def complete(model, tokenizer, prompt_ids: list[int], max_new_tokens: int, device: str) -> str:
    """Жадный ответ модели на уже токенизированный промпт."""
    tokens, generated = sample(model, prompt_ids, 1, max_new_tokens, model.context_length,
                               _stops(tokenizer), 0, device)
    start = len(prompt_ids)
    return tokenizer.decode(tokens[0, start:][generated[0, start:]].tolist(), skip_special_tokens=True).strip()


def rouge_l(prediction: str, reference: str) -> float:
    a, b = prediction.lower().split(), reference.lower().split()
    if not a or not b:
        return 0.0
    row = [0] * (len(b) + 1)
    for x in a:
        previous = 0
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], previous + 1 if x == y else max(row[j], row[j - 1])
    lcs = row[-1]
    return 2 * lcs / (len(a) + len(b))


def instruction_following(model, tokenizer, folder, metric: str, limit: int,
                          max_new_tokens: int, device: str) -> float | None:
    """Ответ модели на первый вопрос диалога против эталона из val."""
    data = np.memmap(folder / "data.bin", dtype=np.int16, mode="r")
    index = pd.read_parquet(folder / "index.parquet")
    start_id = tokenizer.convert_tokens_to_ids("<|assistant_start|>")
    end_id = tokenizer.convert_tokens_to_ids("<|assistant_end|>")
    scores = []
    for start, length in zip(index["start_offset"], index["length"]):
        ids = data[start:start + length].tolist()
        if start_id not in ids or end_id not in ids:
            continue
        begin, end = ids.index(start_id) + 1, ids.index(end_id)
        if begin >= end or begin >= model.context_length:
            continue
        reference = tokenizer.decode(ids[begin:end], skip_special_tokens=True).strip()
        answer = complete(model, tokenizer, ids[:begin], max_new_tokens, device)
        if metric == "exact_match":
            scores.append(float(is_correct(answer, reference)))
        else:
            scores.append(rouge_l(answer, reference))
        if len(scores) >= limit:
            break
    return sum(scores) / len(scores) if scores else None


@torch.no_grad()
def preference_accuracy(model, tokenizer, path, limit: int, device: str) -> float | None:
    """Доля пар, где chosen получает большую среднюю log-вероятность, чем rejected."""
    def score(prompt, answer):
        ids = torch.tensor([prompt + answer], device=device)
        logprobs = F.log_softmax(model(ids[:, :-1]).float(), dim=-1)
        picked = logprobs.gather(2, ids[:, 1:, None])[0, :, 0]
        return picked[len(prompt) - 1:].mean().item()

    hits = []
    for row in pq.read_table(path).to_pylist():
        prompt = [tokenizer.bos_token_id] + row["prompt_ids"]
        if len(prompt) + max(len(row["chosen_ids"]), len(row["rejected_ids"])) > model.context_length:
            continue
        hits.append(score(prompt, row["chosen_ids"]) > score(prompt, row["rejected_ids"]))
        if len(hits) >= limit:
            break
    return sum(hits) / len(hits) if hits else None


def verifiable_accuracy(model, tokenizer, path, limit: int, max_new_tokens: int, device: str) -> float | None:
    hits = []
    for task in pq.read_table(path).to_pylist():
        if len(task["prompt_ids"]) >= model.context_length:
            continue
        text = complete(model, tokenizer, task["prompt_ids"], max_new_tokens, device)
        hits.append(is_correct(text, task["answer"]))
        if len(hits) >= limit:
            break
    return sum(hits) / len(hits) if hits else None


def qa_accuracy(model, tokenizer, source, limit: int, max_new_tokens: int, device: str) -> dict:
    """QA-бенчмарк: свободный ответ сравнивается с эталоном."""
    if source.kind == "local":
        import json
        with open(source.location, encoding="utf-8") as file:
            rows = [json.loads(line) for line in file if line.strip()]
    else:
        from datasets import load_dataset
        rows = load_dataset(source.location, source.subset, split=source.split or "test",
                            revision=source.revision, streaming=True)
    hits = []
    for row in rows:
        text = f"<|user_start|>\n{row[source.question_field]}\n<|assistant_start|>\n"
        ids = [tokenizer.bos_token_id] + tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= model.context_length:
            continue
        answer = complete(model, tokenizer, ids, max_new_tokens, device)
        hits.append(is_correct(answer, str(row[source.reference_field])))
        if len(hits) >= limit:
            break
    return {"name": source.name, "accuracy": sum(hits) / len(hits) if hits else 0.0, "total": len(hits)}
