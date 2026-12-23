"""DPO: пары (prompt + chosen, prompt + rejected) из preferences.parquet."""
from pathlib import Path

import pyarrow.parquet as pq
import torch

IGNORE_INDEX = -100


class DPODataset:
    def __init__(self, path: Path, max_len: int, bos_id: int):
        if not path.exists():
            raise FileNotFoundError(f"Нет файла пар: {path}")
        self.rows = []
        for row in pq.read_table(path).to_pylist():
            prompt = [bos_id] + row["prompt_ids"]
            if len(prompt) + max(len(row["chosen_ids"]), len(row["rejected_ids"])) <= max_len:
                self.rows.append((prompt, row["chosen_ids"], row["rejected_ids"]))
        if not self.rows:
            raise ValueError(f"Все пары в {path} длиннее max_len={max_len}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def dpo_collate_fn(batch):
    result = {}
    for name, column in (("chosen", 1), ("rejected", 2)):
        width = max(len(row[0]) + len(row[column]) for row in batch)
        ids = torch.zeros(len(batch), width, dtype=torch.long)
        labels = torch.full_like(ids, IGNORE_INDEX)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(batch):
            sequence = row[0] + row[column]
            ids[i, :len(sequence)] = torch.tensor(sequence)
            labels[i, len(row[0]):len(sequence)] = torch.tensor(row[column])
            mask[i, :len(sequence)] = 1
        result |= {f"{name}_ids": ids, f"{name}_labels": labels, f"{name}_mask": mask}
    return result
