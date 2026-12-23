# DenseType1
### Диаграмма 
```mermaid
flowchart TD
    Input["Input IDs"] --> Emb["Embedding Layer"]
    Emb --> Pos["ROPE Position Encoding"]
    Pos --> Blocks["Transformer Blocks (N layers)"]

    subgraph TransformerBlock ["One Transformer Block"]
        direction TB
        Norm1["Norm1 (Attention)"] --> Attn["Attention"]
        Attn --> Add1["Add (Residual)"]
        Add1 --> Norm2["Norm2 (MLP)"]
        Norm2 --> MLP["MLP Layer"]
        MLP --> Add2["Add (Residual)"]
    end

    Blocks --> FinalNorm["Final Normalization"]
    FinalNorm --> Head["LM Head (Linear)"]
    Head --> Logits["Output Logits"]

    Docs["Document IDs"] --> MaskGen["Block Mask Generator"]
    AttnMask["Attention Mask"] --> MaskGen
    MaskGen --> Blocks

    style Input fill:#f9f,stroke:#333
    style Logits fill:#bbf,stroke:#333
    style TransformerBlock fill:#eef,stroke:#333,stroke-dasharray: 5 5
```

## Спецификация архитектуры LLM (DenseType1)
Общее описание
- Тип модели: авторегрессионный декодер (causal language model) на базе Transformer.
- Вариация: DenseType1 — плотная архитектура с гибкой генерацией масок (flex_attention).
- Ключевая особенность: поддержка маскирования по документам (document_ids) или по стандартной attention-маске, что позволяет моделировать границы документов внутри контекста без нарушения причинности.

## Основные компоненты
|Компонент|	Описание|	Параметры из кода|
|---|---|---|
|Embedding	|Токенизатор → векторное представление	|cfg.embeddings.token|
|ROPE	|Rotary Position Embeddings, общие для всех слоёв	|cfg.position_encoding, head_dim, max_length|
|Transformer Blocks	|N идентичных блоков с attention + MLP	|cfg.model.num_layers|
|Attention	|Гибкое внимание с кастомными масками (BlockMask)	|cfg.attention, flex_attention|
|MLP	|Многослойный перцептрон на каждый блок|	cfg.mlp|
|Normalizations	|Нормализация: PreNorm или PostNorm	|cfg.block.norm_position|
|LM Head	|Проекция в пространство словаря|	hidden_size → vocab_size, tie_embeddings при необходимости|