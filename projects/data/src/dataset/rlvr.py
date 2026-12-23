"""DATA для rlvr: задача + эталонный ответ. Текст задач не чистится, чтобы не испортить условие."""
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from transformers import PreTrainedTokenizerFast


def _rows(source: dict, token: str | None):
    if source["kind"] == "local":
        with open(source["location"], encoding="utf-8") as file:
            yield from (json.loads(line) for line in file if line.strip())
        return
    from datasets import load_dataset

    yield from load_dataset(
        source["location"], source.get("subset"), split=source.get("split", "train"),
        revision=source.get("revision", "main"), streaming=True, token=token,
    )


def build_rlvr_tasks(config_path: Path, work_dir: Path, token: str | None = None) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))["rlvr"]
    tokenizer = PreTrainedTokenizerFast.from_pretrained((work_dir / "tokenizer").as_posix())
    tasks = []
    for source in cfg["sources"]:
        for row in _rows(source, token):
            prompt = str(row[source.get("prompt_field", "prompt")]).strip()
            answer = str(row[source.get("answer_field", "answer")])
            if source.get("answer_after"):
                answer = answer.split(source["answer_after"])[-1]
            answer = answer.strip()
            if not prompt or not answer:
                continue
            # тот же формат диалога, что и в SFT
            text = f"<|user_start|>\n{prompt}\n<|assistant_start|>\n"
            ids = [tokenizer.bos_token_id] + tokenizer.encode(text, add_special_tokens=False)
            tasks.append({"prompt_ids": ids, "answer": answer, "source": source["name"]})
            if len(tasks) >= cfg["max_tasks"]:
                break
        if len(tasks) >= cfg["max_tasks"]:
            break
    if len(tasks) < 2:
        raise ValueError("Для rlvr нужно хотя бы 2 задачи")

    random.Random(cfg["seed"]).shuffle(tasks)
    val_size = max(1, int(len(tasks) * cfg["val_split_ratio"]))
    for split, rows in (("val", tasks[:val_size]), ("train", tasks[val_size:])):
        folder = work_dir / "dataset" / split
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), folder / "tasks.parquet")
    return {"train_tasks": len(tasks) - val_size, "val_tasks": val_size}
