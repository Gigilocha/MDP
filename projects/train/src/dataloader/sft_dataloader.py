import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict


"""
Заметка:
    Датасет для SFT с memmap и индексами примеров.
        
    Возвращает:
        - input_ids: [max_len] — полная последовательность (prompt + response + padding)
        - labels: [max_len] — сдвинутые токены, -100 на промпте и паддинге
        - attention_mask: [max_len] — 1=реальный токен, 0=паддинг
        
    Контракт labels:
        labels[i] = токен, который модель должна предсказать после input_ids[i]
        labels[:prompt_length - 1] = -100  (модель не учится на промпте)
        labels[length - 1:] = -100         (паддинг и последний токен)
""" 


class SFTDataset:
    def __init__(
        self,
        bin_path: Path,
        parquet_path: Path,
        max_len: int,
        dtype: np.dtype = np.int32,
        ignore_index: int = -100,
    ):
        if not bin_path.exists():
            raise FileNotFoundError(f"Binary data not found: {bin_path}")
        if not parquet_path.exists():
            raise FileNotFoundError(f"Index not found: {parquet_path}")
        
        self.max_len = max_len
        self.dtype = dtype
        self.ignore_index = ignore_index
        
        # Читаем бинарные данные через memmap (нулевое потребление RAM)
        self.data = np.memmap(bin_path, dtype=self.dtype, mode='r')
        
        # Загружаем метаданные
        df = pd.read_parquet(parquet_path)
        df = df.sort_values('start_offset').reset_index(drop=True)
        
        self.start_offsets = df['start_offset'].values.astype(np.int64)
        self.lengths = df['length'].values.astype(np.int64)
        self.prompt_lengths = df['prompt_length'].values.astype(np.int64)
        
        self.num_examples = len(df)
    
    def __len__(self) -> int:
        return self.num_examples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = self.start_offsets[idx]
        length = self.lengths[idx]
        prompt_length = self.prompt_lengths[idx]
        
        # Обрезаем до max_len
        length = min(length, self.max_len)
        prompt_length = min(prompt_length, length)
        
        # Читаем токены из memmap
        tokens = self.data[start:start + length].astype(np.int64)
        
        # 1. input_ids: padding до max_len (0 = pad token)
        input_ids = np.full(self.max_len, 0, dtype=np.int64)
        input_ids[:length] = tokens
        
        # 2. labels: сдвиг влево + маскировка
        labels = np.full(self.max_len, self.ignore_index, dtype=np.int64)
        
        # Сдвиг: labels[i] = input_ids[i+1] (предсказываем следующий токен)
        if length > 1:
            labels[:length - 1] = input_ids[1:length]
        
        # Маскировка промпта: модель не учится предсказывать токены промпта
        # labels[i] предсказывает input_ids[i+1], поэтому маскируем i < prompt_length - 1
        if prompt_length > 1:
            labels[:prompt_length - 1] = self.ignore_index
        
        # 3. attention_mask: 1 для реальных токенов, 0 для паддинга
        attention_mask = np.zeros(self.max_len, dtype=np.int64)
        attention_mask[:length] = 1
        
        return {
            "input_ids": torch.from_numpy(input_ids),
            "labels": torch.from_numpy(labels),
            "attention_mask": torch.from_numpy(attention_mask),
        }


def sft_collate_fn(batch: list[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Собирает батч из списка примеров.
    
    PyTorch DataLoader по умолчанию умеет стэкать словари тензоров,
    но явно указываем collate_fn для ясности и будущего расширения.
    """
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
    }