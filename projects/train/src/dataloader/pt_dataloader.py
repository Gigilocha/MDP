import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict


"""
Заметка: 
    Датасет для packed pre-training с memmap и бинарным поиском документов.
        
    Возвращает:
        - input_ids: токены окна [seq_len]
        - labels: сдвинутые токены с маскировкой границ документов [seq_len]
        - document_ids: ID документа для каждого токена [seq_len]
        
    Маска строится в модели из document_ids.
"""


class PackedLLMDataset:
    def __init__(self, bin_path: Path, parquet_path: Path, context_length: int, dtype=np.int32):
        # Валидация путей
        if not bin_path.exists():
            raise FileNotFoundError(f"Binary data not found: {bin_path}")
        if not parquet_path.exists():
            raise FileNotFoundError(f"Index not found: {parquet_path}")
        
        self.context_length = context_length
        self.dtype = dtype
        
        # 1. Читаем бинарные данные через memmap (нулевое потребление RAM)
        self.data = np.memmap(bin_path, dtype=self.dtype, mode='r')
        self.num_windows = len(self.data) // context_length
        
        if self.num_windows == 0:
            raise ValueError(
                f"Dataset too small: {len(self.data)} tokens < context_length {context_length}"
            )
        
        # 2. Загружаем метаданные и извлекаем ТОЛЬКО точки начала документов
        df = pd.read_parquet(parquet_path)
        df = df.sort_values('start_offset').reset_index(drop=True)
        self.doc_starts = df['start_offset'].values.astype(np.int64)
        self.doc_lengths = df['length'].values.astype(np.int64)
    
    def __len__(self) -> int:
        return self.num_windows
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start_idx = idx * self.context_length
        end_idx = start_idx + self.context_length
        
        # 1. Токены окна
        window_tokens = self.data[start_idx:end_idx]
        input_ids = torch.from_numpy(window_tokens.astype(np.int64))
        
        # 2. Правильный сдвиг labels ВЛЕВО (предсказываем следующий токен)
        labels = input_ids.clone()
        labels[:-1] = input_ids[1:]
        labels[-1] = -100  # последний токен не имеет следующего
        
        # 3. Бинарный поиск документов
        first_doc_idx = np.searchsorted(self.doc_starts, start_idx, side='right') - 1
        first_doc_idx = max(0, first_doc_idx)
        
        doc_ids = np.zeros(self.context_length, dtype=np.int32)
        
        current_doc_id = first_doc_idx
        while current_doc_id < len(self.doc_starts):
            doc_start = self.doc_starts[current_doc_id]
            doc_end = doc_start + self.doc_lengths[current_doc_id]
            
            # Проверяем перекрытие с окном
            overlap_start = max(start_idx, doc_start)
            overlap_end = min(end_idx, doc_end)
            
            if overlap_start >= end_idx:
                break  # вышли за пределы окна
            
            if overlap_end > overlap_start:
                window_start_pos = overlap_start - start_idx
                window_end_pos = overlap_end - start_idx
                
                # Заполняем document_ids
                doc_ids[window_start_pos:window_end_pos] = current_doc_id
                
                # Маскируем предсказание первого токена нового документа
                # (не хотим, чтобы модель училась предсказывать начало нового из конца предыдущего)
                if window_start_pos > 0:
                    labels[window_start_pos - 1] = -100
            
            current_doc_id += 1
        
        # 4. Document IDs
        doc_ids_tensor = torch.from_numpy(doc_ids)
        
        return {
            "input_ids": input_ids,
            "labels": labels,
            "document_ids": doc_ids_tensor,
        }