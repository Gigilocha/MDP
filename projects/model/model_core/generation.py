"""Простая пакетная генерация и проверка ответа (для RLVR и метрик EVAL)."""
import re

import torch


@torch.no_grad()
def sample(model, prompt_ids: list[int], n: int, max_new_tokens: int, max_len: int,
           stop_ids: set[int], temperature: float = 1.0, device: str = "cpu"):
    """n продолжений одного промпта. temperature=0 — жадно.
    Возвращает (tokens [n, T], mask сгенерированных [n, T])."""
    tokens = torch.tensor([prompt_ids] * n, device=device)
    generated = torch.zeros_like(tokens, dtype=torch.bool)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(min(max_new_tokens, max_len - len(prompt_ids))):
        logits = model(tokens)[:, -1].float()
        if temperature > 0:
            next_token = torch.multinomial(torch.softmax(logits / temperature, -1), 1)
        else:
            next_token = logits.argmax(-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], 1)
        generated = torch.cat([generated, ~done[:, None]], 1)
        for stop in stop_ids:
            done |= next_token[:, 0] == stop
        if done.all():
            break
    return tokens, generated


def is_correct(completion: str, answer: str) -> bool:
    """Числовой эталон сравнивается с последним числом ответа, текстовый — целиком."""
    def normalize(text):
        return " ".join(text.lower().split()).strip(" .")

    number = r"-?\d+(?:[.,]\d+)?"
    expected = normalize(answer)
    if re.fullmatch(number, expected):
        found = re.findall(number, completion)
        return bool(found) and float(found[-1].replace(",", ".")) == float(expected.replace(",", "."))
    return normalize(completion) == expected
