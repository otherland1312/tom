"""Merge a LoRA adapter into the 16-bit base and save HF safetensors. Usage: merge.py runs/tom-v1"""
import sys
from pathlib import Path
from unsloth import FastLanguageModel
run = Path(sys.argv[1]).resolve()
model, tok = FastLanguageModel.from_pretrained(str(run / "adapter"), max_seq_length=8192, load_in_4bit=False, dtype=None)
model.save_pretrained_merged(str(run / "merged"), tok, save_method="merged_16bit")
print("merged ->", run / "merged")
