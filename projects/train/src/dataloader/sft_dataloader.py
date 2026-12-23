"""SFT: учим только реплики ассистента (любое число ходов)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

IGNORE_INDEX = -100


def assistant_mask(tokens: np.ndarray, start_id: int, end_id: int, eos_id: int | None) -> np.ndarray:
    """True там, где токен должна сгенерировать модель: после <|assistant_start|>
    до <|assistant_end|> включительно, плюс eos сразу после него."""
    mask = np.zeros(len(tokens), dtype=bool)
    inside = False
    for i, token in enumerate(tokens):
        if inside:
            mask[i] = True
            inside = token != end_id
        elif token == start_id:
            inside = True
        elif token == eos_id and i and tokens[i - 1] == end_id:
            mask[i] = True
    return mask


class SFTDataset:
    def __init__(self, bin_path: Path, parquet_path: Path, max_len: int, tokenizer, dtype=np.int16):
        for path in (bin_path, parquet_path):
            if not path.exists():
                raise FileNotFoundError(f"Нет файла данных: {path}")
        self.max_len = max_len
        self.data = np.memmap(bin_path, dtype=dtype, mode="r")
        index = pd.read_parquet(parquet_path).sort_values("start_offset")
        self.start_id = tokenizer.convert_tokens_to_ids("<|assistant_start|>")
        self.end_id = tokenizer.convert_tokens_to_ids("<|assistant_end|>")
        self.eos_id = tokenizer.eos_token_id

        # Примеры, где после обрезки не осталось ни одного токена ответа, дали бы loss = nan
        self.examples = []
        for start, length in zip(index["start_offset"], index["length"]):
            tokens = self.data[start:start + min(length, max_len)]
            if assistant_mask(tokens, self.start_id, self.end_id, self.eos_id)[1:].any():
                self.examples.append((int(start), int(len(tokens))))
        if not self.examples:
            raise ValueError(f"В {parquet_path} нет ни одного примера с ответом ассистента")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start, length = self.examples[idx]
        tokens = self.data[start:start + length].astype(np.int64)
        mask = assistant_mask(tokens, self.start_id, self.end_id, self.eos_id)

        input_ids = np.zeros(self.max_len, dtype=np.int64)
        input_ids[:length] = tokens
        labels = np.full(self.max_len, IGNORE_INDEX, dtype=np.int64)
        labels[:length - 1] = np.where(mask[1:], tokens[1:], IGNORE_INDEX)  # сдвиг на 1
        attention_mask = np.zeros(self.max_len, dtype=np.int64)
        attention_mask[:length] = 1
        return {
            "input_ids": torch.from_numpy(input_ids),
            "labels": torch.from_numpy(labels),
            "attention_mask": torch.from_numpy(attention_mask),
        }


def sft_collate_fn(batch):
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}
