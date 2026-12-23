import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "train" / "src"), str(ROOT / "model")]

import numpy as np
import torch

from dataloader.sft_dataloader import assistant_mask
from model_core.generation import is_correct
from train.rlvr import train_step as rlvr


def test_only_assistant_replies_are_trained():
    start, end, eos = 1, 2, 3
    tokens = np.array([9, 7, start, 5, 5, end, 7, start, 6, end, eos])
    trained = np.flatnonzero(assistant_mask(tokens, start, end, eos)).tolist()
    assert trained == [3, 4, 5, 8, 9, 10]


def test_answer_check():
    assert is_correct("2 + 2 = 4.", "4")
    assert not is_correct("answer is 40", "4")
    assert is_correct(" Paris. ", "paris")


def test_grpo_pushes_toward_rewarded_answer(monkeypatch):
    """Два ответа: верный (токен 1) и неверный (токен 2). Шаг должен поднять верный."""
    logits = torch.zeros(3, requires_grad=True)

    def model(inputs):
        return logits.expand(*inputs.shape, 3)

    tokens = torch.tensor([[0, 1], [0, 2]])
    monkeypatch.setattr(rlvr, "sample", lambda *a, **k: (tokens, tokens > 0))
    tokenizer = SimpleNamespace(
        eos_token_id=0, convert_tokens_to_ids=lambda _: 0,
        decode=lambda ids, **k: "yes" if ids == [1] else "no",
    )
    cfg = SimpleNamespace(group_size=2, max_new_tokens=1, temperature=1.0, beta=0.1,
                          gradient_accumulation_steps=1)
    reference = lambda inputs: torch.zeros(*inputs.shape, 3)
    _, metrics = rlvr.rlvr_train_step(model, reference, {"prompt_ids": [0], "answer": "yes"},
                                      tokenizer, cfg, 8, "cpu")
    assert metrics["reward"] == 0.5
    assert logits.grad[1] < 0 < logits.grad[2]  # градиентный спуск поднимет токен 1
