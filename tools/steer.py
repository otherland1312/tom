"""Step 4 of the interpretability work: is the persona one direction you can add and remove?

extract: 200 Tom training texts (src 'gen'), teacher-forced. Per layer, mean residual stream over the assistant
         tokens, once with the full v2 LoRA and once with only layers 0-15 active (the brevity half).
         persona[L] = mean_full[L] - mean_brief[L]   (what the late half of the adapter writes, on average)
         brevity[L] = mean_brief[L] - mean_base[L]   (stored for later)
sweep:   16 validation chat prompts (never the held-out test prompts). The direction is added to the output of
         one decoder layer at every position:  base + a*persona[L],  brief + a*persona[L],  full - a*persona[L].
final:   the chosen settings on the 60 held-out prompts and 200 GSM8K test problems.

KNOWN BUG (sweep of 2026-11-28): with all LoRA modules off ("base" config) the forward hook fires only on the
prompt, not during generation, so the base+persona rows in sweep.jsonl are invalid. Brief and full rows are fine.

Usage: uv run python tools/steer.py extract | sweep | final --add L:a --sub L:a
Output: eval/interp/steer/dirs.pt, sweep.jsonl, final.jsonl
"""
import argparse, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
ap = argparse.ArgumentParser()
ap.add_argument("phase", choices=["extract", "sweep", "final"])
ap.add_argument("--adapter", default="runs/tom-v2/adapter")
ap.add_argument("--add", default="", help="final: layer:alpha for base + persona")
ap.add_argument("--sub", default="", help="final: layer:alpha for full - persona")
ap.add_argument("--limit", type=int, default=0, help="smoke test: items per set")
a = ap.parse_args()

from unsloth import FastLanguageModel
import torch
_argv, sys.argv = sys.argv, sys.argv[:1]
import ablate_layers as AL   # reuses CONFIGS, set_config, messages, split, score (it parses argv on import)
sys.argv = _argv
import eval_model as E

OUT = ROOT / "eval/interp/steer"; OUT.mkdir(parents=True, exist_ok=True)
LIMITS = {"persona": 1536, "gsm8k": 2048}


def load():
    model, tok = FastLanguageModel.from_pretrained(a.adapter, max_seq_length=8192, load_in_4bit=True)
    tok = getattr(tok, "tokenizer", tok)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    for _, mod in model.named_modules():
        if isinstance(getattr(mod, "scaling", None), dict) and "default" in mod.scaling:
            mod._orig_scaling = mod.scaling["default"]
    layers = [m for n, m in model.named_modules() if n.endswith(tuple(f"layers.{i}" for i in range(32)))
              and n.split(".")[-1].isdigit() and "language_model" in n]
    assert len(layers) == 32, len(layers)
    return model, tok, layers


def hidden(out):
    return out[0] if isinstance(out, tuple) else out


class Steer:
    """Forward hook that adds vec to one decoder layer's output (all positions)."""
    def __init__(self, layers): self.layers, self.h, self.calls = layers, None, 0
    def set(self, L=None, vec=None):
        if self.h: self.h.remove(); self.h = None
        if L is None: return
        def hook(mod, inp, out):
            self.calls += 1
            h = hidden(out); h2 = h + vec.to(h.dtype)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        self.h = self.layers[L].register_forward_hook(hook)


def train_texts(n):
    rs = [json.loads(l) for l in open(ROOT / "data/sft_v2/train.jsonl")]
    rs = [r for r in rs if r["src"] == "gen" and len(r["messages"]) <= 3 and not r["tools"]]
    random.Random(0).shuffle(rs)
    return rs[:n]


def extract(model, tok, layers):
    texts = train_texts(a.limit or 200)
    means = {}
    for cfg in ("base", "only_L0-15", "full"):
        AL.set_config(model, AL.CONFIGS[cfg])
        acc, cnt = torch.zeros(32, model.config.get_text_config().hidden_size, device="cuda", dtype=torch.float64), 0
        cur = {}
        hs = [l.register_forward_hook(lambda m, i, o, k=k: cur.__setitem__(k, hidden(o))) for k, l in enumerate(layers)]
        for r in texts:
            msgs = r["messages"]
            pre = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs, tokenize=False)
            ids = tok(full, return_tensors="pt", add_special_tokens=False).input_ids[:, :4096].cuda()
            p = len(tok(pre, add_special_tokens=False).input_ids)
            with torch.no_grad(): model(input_ids=ids)
            for k in range(32): acc[k] += cur[k][0, p:].double().sum(0)
            cnt += ids.shape[1] - p
        for h in hs: h.remove()
        means[cfg] = (acc / cnt).float().cpu()
        print(f"{cfg}: {cnt} assistant tokens", flush=True)
    persona, brevity = means["full"] - means["only_L0-15"], means["only_L0-15"] - means["base"]
    norm = means["base"].norm(dim=1)
    torch.save({"persona": persona, "brevity": brevity, "means": means}, OUT / "dirs.pt")
    for L in range(0, 32, 2):
        print(f"L{L:2d} |persona| {persona[L].norm():7.2f}  |brevity| {brevity[L].norm():7.2f}  |mean h| {norm[L]:7.2f}")


def run(model, tok, steer, cfg, L, vec, items, tag, out_f):
    AL.set_config(model, AL.CONFIGS[cfg]); steer.set(L, vec)
    t0, rows = time.time(), []
    for bench, limit in LIMITS.items():
        group = [it for it in items if it["bench"] == bench]
        for s in range(0, len(group), 16):
            chunk = group[s:s + 16]
            prompts = [tok.apply_chat_template(AL.messages(it)[0], tokenize=False, add_generation_prompt=True) for it in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            torch.manual_seed(0)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=limit, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for it, text in zip(chunk, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)):
                th, ans, cut = AL.split(text.split("<|im_end|>")[0].replace("<|endoftext|>", ""))
                rows.append({"tag": tag, "bench": bench, "id": it.get("id"), **AL.score(it, th, ans, cut),
                             "think": th[-1500:], "answer": ans[-1500:]})
    steer.set()
    with open(out_f, "a") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    p = [r for r in rows if r["bench"] == "persona"]; g = [r for r in rows if r["bench"] == "gsm8k"]
    msg = f"{tag:26} persona {sum(r['ok'] for r in p)}/{len(p)} think_tom {sum(r['think_tom'] for r in p)}/{len(p)}"
    if g: msg += f"  gsm {sum(r['ok'] for r in g)}/{len(g)}"
    print(msg + f"  think {sum(r['think_len'] for r in rows) // max(1, len(rows))}  cut {sum(r['cut'] for r in rows)}"
          f"  ({(time.time() - t0) / 60:.1f} min, hook calls {steer.calls})", flush=True)


def chat_items(path, n, src="gen"):
    rs = [json.loads(l) for l in open(ROOT / path)]
    if src: rs = [r for r in rs if r.get("src") == src and not r["tools"]]
    out = []
    for r in rs[:n]:
        q = r["prompt"] if "prompt" in r else next(m["content"] for m in r["messages"] if m["role"] == "user")
        out.append({"bench": "persona", "q": q, "id": r["id"]})
    return out


def main():
    model, tok, layers = load()
    if a.phase == "extract": return extract(model, tok, layers)
    D = torch.load(OUT / "dirs.pt")["persona"].cuda()
    steer = Steer(layers)
    if a.phase == "sweep":
        items = chat_items("data/sft_v2/val.jsonl", a.limit or 16)
        f = OUT / "sweep.jsonl"
        done = {json.loads(l)["tag"] for l in open(f)} if f.exists() else set()
        plan = [("base", None, 0, "base")] + [("only_L0-15", None, 0, "brief"), ("full", None, 0, "full")]
        plan += [("base", L, al, f"base+{al}p@L{L}") for L in (16, 20, 24, 28) for al in (1, 2, 4)]
        plan += [("only_L0-15", L, al, f"brief+{al}p@L{L}") for L in (16, 20, 24, 28) for al in (1, 2)]
        plan += [("full", L, -al, f"full-{al}p@L{L}") for L in (16, 20, 24, 28) for al in (1, 2)]
        for cfg, L, al, tag in plan:
            if tag in done: continue
            run(model, tok, steer, cfg, L, None if L is None else al * D[L], items, tag, f)
    else:
        n = a.limit or 10**6
        items = chat_items("data/sft_v2/heldout_prompts.jsonl", min(n, 60), src=None)
        items += [{**it, "bench": "gsm8k"} for it in E.gsm_items(min(n, 200))]
        f = OUT / "final.jsonl"
        done = {json.loads(l)["tag"] for l in open(f)} if f.exists() else set()
        plan = [("base", None, 0, "base"), ("only_L0-15", None, 0, "brief"), ("full", None, 0, "full")]
        if a.add: L, al = map(float, a.add.split(":")); plan.append(("base", int(L), al, f"base+{al:g}p@L{int(L)}"))
        if a.sub: L, al = map(float, a.sub.split(":")); plan.append(("full", int(L), -al, f"full-{al:g}p@L{int(L)}"))
        for cfg, L, al, tag in plan:
            if tag in done: continue
            run(model, tok, steer, cfg, L, None if L is None else al * D[L], items, tag, f)


if __name__ == "__main__":
    main()
