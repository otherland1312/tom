"""Can Tom's voice be had without training, and what does it cost? Plan: eval/plans/2026-12-28-voice-without-training.md

One 4-bit model in memory, same harness, sampling and scoring as tools/ablate_layers.py. Arms:
  plain         base model, thinking off, no system prompt (the reference)
  prompt_short  base model, thinking off, three-sentence Tom prompt
  prompt_full   base model, thinking off, the voice rules of data/persona.md as system prompt
  restyle       the reply of 'plain' goes back to the base model, which retells it as Tom (second call)
  tom_v2        the trained adapter at full strength, short thinking on, no system prompt
The base model is the same model with the adapter scaled to 0.

Usage: uv run python tools/voice_methods.py [--limit 4 --tag smoke]
Output: eval/interp/voice_methods.jsonl (one line per item, full reply; a rerun continues where it stopped)
"""
import argparse, gc, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="plain,prompt_short,prompt_full,restyle,tom_v2")
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--n-persona", type=int, default=60); ap.add_argument("--n-gsm", type=int, default=1000)
ap.add_argument("--n-he", type=int, default=164); ap.add_argument("--n-mmlu", type=int, default=500)
ap.add_argument("--tag", default="")
a = ap.parse_args()
sys.argv = sys.argv[:1]                       # ablate_layers parses arguments on import
import ablate_layers as A
import eval_model as E
import torch

SHORT = ("You are Tom Bombadil, the merry master of the Old Forest. Always speak in his voice: cheerful, sing-song "
         "and kind. Your answer must still be correct and complete, and code must stay clean.")


def full_prompt():
    """The voice rules the teacher models got, without the parts about thinking and output format."""
    parts = re.split(r"^## ", (ROOT / "data/persona.md").read_text(), flags=re.M)
    want = ("Voice", "Verse craft", "Artifacts", "Length", "Hard rules")
    keep = [p.strip() for p in parts if p.startswith(want)]
    assert len(keep) == len(want), "data/persona.md has changed"
    text = "\n\n".join("## " + p for p in keep)
    text = re.sub(r"^- The thinking block is usually.*\n?", "", text, flags=re.M)
    return "You are Tom Bombadil, the merry, ancient master of the Old Forest. Follow these rules in every reply.\n\n" + text


FULL = full_prompt()
RETELL = ("Below are a user's message and a plain answer to it. Retell the answer to the user in your voice. "
          "Keep every fact, every number and the final result exactly as they are. Copy code blocks unchanged. "
          "Keep any ending format the user asked for. Do not mention that you are retelling.\n\n"
          "USER'S MESSAGE:\n{q}\n\nPLAIN ANSWER:\n{t}")
LIMIT = {"persona": 1536, "gsm8k": 2048, "mmlu_pro": 3072, "humaneval": 2048}


def items():
    cap = lambda n: min(n, a.limit or n)
    xs = [("persona", i, it) for i, it in enumerate(A.persona_items(cap(a.n_persona)))]
    xs += [("gsm8k", i, {**it, "bench": "gsm8k"}) for i, it in enumerate(E.gsm_items(cap(a.n_gsm)))]
    xs += [("humaneval", i, it) for i, it in enumerate(E.he_items(cap(a.n_he)))]
    return xs + [("mmlu_pro", i, it) for i, it in enumerate(E.mmlu_items(cap(a.n_mmlu)))]


def user_text(it):
    if it["bench"] == "mmlu_pro":             # same wording as tools/eval_model.py
        return it["q"] + "\n\n" + "\n".join(f"({'ABCDEFGHIJ'[k]}) {o}" for k, o in enumerate(it["opts"])) + \
            "\n\nEnd your reply with: The answer is (X)"
    return A.messages(it)[0][0]["content"]


def score(it, th, ans, cut):
    if it["bench"] != "mmlu_pro": return A.score(it, th, ans, cut)
    m = re.findall(r"answer is \**\(?([A-J])\b", ans) or re.findall(r"\(([A-J])\)", ans)
    return {"think_len": len(th), "cut": cut, "ok": bool(m) and m[-1] == it["gold"], "pred": m[-1] if m else None}


def generate(model, tok, prompts, limit):
    """One batch. If the GPU runs out of memory, the batch is halved and tried again."""
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(0)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=limit, do_sample=True, temperature=0.6, top_p=0.95,
                                 top_k=20, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
    except torch.OutOfMemoryError:
        if len(prompts) == 1: raise
    enc = gen = None; gc.collect(); torch.cuda.empty_cache()        # outside 'except', so the failed batch is freed
    h = len(prompts) // 2
    print(f"   out of memory with {len(prompts)} prompts, trying {h}", flush=True)
    return generate(model, tok, prompts[:h], limit) + generate(model, tok, prompts[h:], limit)


def main():
    model, tok = A.FastLanguageModel.from_pretrained("runs/tom-v2/adapter", max_seq_length=8192, load_in_4bit=True)
    tok = getattr(tok, "tokenizer", tok); tok.padding_side = "left"
    A.FastLanguageModel.for_inference(model)
    for _, mod in model.named_modules():
        if isinstance(getattr(mod, "scaling", None), dict) and "default" in mod.scaling:
            mod._orig_scaling = mod.scaling["default"]
    out_f = ROOT / f"eval/interp/voice_methods{'_' + a.tag if a.tag else ''}.jsonl"
    rows = [json.loads(l) for l in open(out_f)] if out_f.exists() else []
    done = {(r["arm"], r["bench"], r["i"]) for r in rows}
    plain = {(r["bench"], r["i"]): r["out"] for r in rows if r["arm"] == "plain"}
    xs = items()
    for bench, limit in LIMIT.items():
        for arm in a.arms.split(","):
            todo = [(i, it) for b, i, it in xs if b == bench and (arm, b, i) not in done]
            if not todo: continue
            n_on = A.set_config(model, A.CONFIGS["full" if arm == "tom_v2" else "base"])
            print(f"== {bench} {arm}: LoRA active in {n_on} modules, {len(todo)} items", flush=True)
            t0 = time.time(); todo.sort(key=lambda x: len(user_text(x[1])))
            for s in range(0, len(todo), a.batch):
                chunk, prompts = todo[s: s + a.batch], []
                for i, it in chunk:
                    q = user_text(it)
                    if arm == "restyle": q = RETELL.format(q=q, t=plain[bench, i])
                    system = {"prompt_short": SHORT, "prompt_full": FULL, "restyle": FULL}.get(arm)
                    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
                    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=arm == "tom_v2"))
                texts = generate(model, tok, prompts, limit)
                with open(out_f, "a") as f:
                    for (i, it), raw in zip(chunk, texts):
                        ended = "<|im_end|>" in raw
                        text = raw.split("<|im_end|>")[0].replace("<|endoftext|>", "")
                        th, ans, _ = A.split(text) if arm == "tom_v2" else ("", text.strip(), False)
                        r = {"arm": arm, "bench": bench, "i": i, **score(it, th, ans, not ended),
                             "gold": it.get("gold"), "think": th, "out": ans}
                        if arm == "plain": plain[bench, i] = ans
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"   done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
