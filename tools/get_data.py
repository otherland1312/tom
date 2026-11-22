"""Download the public benchmark files into data/raw/ (Hugging Face datasets).

Usage: uv run python tools/get_data.py
"""
import json
from pathlib import Path
from datasets import load_dataset

RAW = Path(__file__).resolve().parent.parent / "data/raw"
RAW.mkdir(parents=True, exist_ok=True)


def dump(ds, name):
    with open(RAW / name, "w") as f:
        for r in ds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(ds))


dump(load_dataset("openai/gsm8k", "main", split="train"), "gsm8k_train.jsonl")
dump(load_dataset("openai/gsm8k", "main", split="test"), "gsm8k_test.jsonl")
dump(load_dataset("TIGER-Lab/MMLU-Pro", split="test"), "mmlupro_test.jsonl")
dump(load_dataset("openai/openai_humaneval", split="test"), "humaneval.jsonl")
dump(load_dataset("google-research-datasets/mbpp", "full", split="train"), "mbpp_train.jsonl")
dump(load_dataset("google-research-datasets/mbpp", "full", split="test"), "mbpp_test.jsonl")
