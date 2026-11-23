"""QLoRA fine-tune of Qwen3.5-9B on the Tom SFT set (Unsloth).

Usage: uv run python tools/train.py [--epochs 2 --lr 1e-4 --rank 16 --max-steps 0 --out runs/tom-v1]
Loss is computed only on the assistant messages after the last user message (thinking,
tool calls and answer); system, user, tool results and earlier turns are masked out.
Rows with "tools": true are rendered with the opencode tool definitions.
"""
import argparse, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--max-len", type=int, default=8192)
ap.add_argument("--max-steps", type=int, default=0, help=">0 for a smoke test")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--out", default="runs/tom-v1")
ap.add_argument("--data", default="data/sft")
ap.add_argument("--seed", type=int, default=0, help="LoRA init and data order")
a = ap.parse_args()

from unsloth import FastLanguageModel  # must come before transformers
import torch
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from datasets import Dataset

model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3.5-9B", max_seq_length=a.max_len,
                                               load_in_4bit=True, dtype=None)
tok = getattr(tok, "tokenizer", tok)  # multimodal processor -> text tokenizer
model = FastLanguageModel.get_peft_model(
    model, r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=a.seed)
model.print_trainable_parameters()
import collections; print(collections.Counter(n.split(".")[-3] for n, p in model.named_parameters() if p.requires_grad and "lora_A" in n))


TOOLS = json.loads((ROOT / "data/opencode_capture/tools.json").read_text())


def encode(row):
    msgs, tools = json.loads(row["m"]), (TOOLS if row["tools"] else None)
    render = lambda ms, gen=False: tok.apply_chat_template(ms, tools=tools, tokenize=False, add_generation_prompt=gen)
    ids_of = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    full = render(msgs); f_ids = ids_of(full)
    labels = [-100] * len(f_ids)
    last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    for i in range(last_user + 1, len(msgs)):
        if msgs[i]["role"] != "assistant": continue
        p, e = render(msgs[:i], gen=True), render(msgs[: i + 1])
        assert full.startswith(p) and full.startswith(e), "template prefix mismatch"
        p_ids, e_ids = ids_of(p), ids_of(e)
        assert f_ids[: len(e_ids)] == e_ids and e_ids[: len(p_ids)] == p_ids, "token prefix mismatch"
        labels[len(p_ids): len(e_ids)] = f_ids[len(p_ids): len(e_ids)]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


def load(name):
    rows = [json.loads(l) for l in open(ROOT / a.data / f"{name}.jsonl")]
    ds = Dataset.from_list([{"m": json.dumps(r["messages"]), "tools": bool(r.get("tools"))} for r in rows])
    ds = ds.map(encode, remove_columns=["m", "tools"])
    n = len(ds); ds = ds.filter(lambda x: len(x["input_ids"]) <= a.max_len)  # drop, never cut off labels
    print(f"{name}: {len(ds)} samples, dropped {n - len(ds)} longer than {a.max_len} tokens")
    return ds


train, val = load("train"), load("val")

steps_per_epoch = math.ceil(len(train) / a.accum)
args = TrainingArguments(
    output_dir=str(ROOT / a.out), per_device_train_batch_size=1, gradient_accumulation_steps=a.accum,
    num_train_epochs=a.epochs, max_steps=a.max_steps if a.max_steps > 0 else -1,
    learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=max(1, steps_per_epoch // 10),
    weight_decay=0.0, optim="adamw_8bit", bf16=True, logging_steps=5,
    eval_strategy="steps", eval_steps=max(10, steps_per_epoch // 2), per_device_eval_batch_size=1,
    save_strategy="steps", save_steps=steps_per_epoch, save_total_limit=3,
    report_to="none", seed=a.seed, remove_unused_columns=False)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
trainer.train()
model.save_pretrained(str(ROOT / a.out / "adapter"))
tok.save_pretrained(str(ROOT / a.out / "adapter"))
print("saved", ROOT / a.out / "adapter")
