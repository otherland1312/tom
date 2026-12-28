"""Step 3 of the interpretability work: which layers carry which behavior?

One model in memory (4-bit base + v2 LoRA via PEFT). For each config, the LoRA is switched on only in some
modules (by setting PEFT's per-module scaling to 0 elsewhere), then four small probes run:
  persona   30 held-out chat prompts (3 per category): Tom marker words in thinking and answer
  gsm8k     40 GSM8K test problems: exact final number
  humaneval 30 HumanEval tasks: unit tests in a network-isolated sandbox
  tools     the 20 opencode tool tasks: right tool with required arguments
plus thinking length everywhere. Greedy-ish sampling is not used: same sampling as the real eval (T 0.6),
fixed seed per config. Absolute numbers differ from the Ollama Q8 eval (4-bit NF4, shorter limits);
compare configs with each other and with the 'base' and 'full' anchors.

Usage: uv run python tools/ablate_layers.py [--configs base,full,...] [--batch 16]
Bigger run: --configs base,full,only_L0-15,only_mlp --n-persona 60 --n-gsm 200 --n-he 164 --tag big
Output: eval/interp/ablation.jsonl (one line per item) and eval/interp/ablation_summary.json
"""
import argparse, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
ap = argparse.ArgumentParser()
ap.add_argument("--configs", default="")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--adapter", default="runs/tom-v2/adapter")
ap.add_argument("--limit", type=int, default=0, help="items per probe, for a smoke test")
ap.add_argument("--n-persona", type=int, default=30); ap.add_argument("--n-gsm", type=int, default=40)
ap.add_argument("--n-he", type=int, default=30); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default="", help="output suffix: eval/interp/ablation_<tag>.jsonl")
a = ap.parse_args()

from unsloth import FastLanguageModel
import torch
import eval_model as E  # gsm/humaneval/tool items and checks (tools module only imports stdlib)

OUT = ROOT / "eval/interp"; OUT.mkdir(parents=True, exist_ok=True)
G = range(8)                                   # layer groups of 4: g -> layers 4g..4g+3 (layer 4g+3 is full attention)
ATTN, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")
CONFIGS = {
    "base": [], "full": [(g, k) for g in G for k in ("attn", "mlp")],
    **{f"only_L{8*q}-{8*q+7}": [(g, k) for g in (2*q, 2*q+1) for k in ("attn", "mlp")] for q in range(4)},
    **{f"without_L{8*q}-{8*q+7}": [(g, k) for g in G if g not in (2*q, 2*q+1) for k in ("attn", "mlp")] for q in range(4)},
    "only_L0-15": [(g, k) for g in range(4) for k in ("attn", "mlp")],
    "only_L16-31": [(g, k) for g in range(4, 8) for k in ("attn", "mlp")],
    "only_L20-31": [(g, k) for g in range(5, 8) for k in ("attn", "mlp")],
    "only_attn": [(g, "attn") for g in G], "only_mlp": [(g, "mlp") for g in G],
    # direct tests of "the voice sits in the late MLPs" (same items as --tag big, so results pair up)
    "mlp_L16-31": [(g, "mlp") for g in range(4, 8)],
    "mlp_L0-15": [(g, "mlp") for g in range(4)],
    "L0-15+mlp_L16-31": [(g, k) for g in range(4) for k in ("attn", "mlp")] + [(g, "mlp") for g in range(4, 8)],
    "L0-15+attn_L16-31": [(g, k) for g in range(4) for k in ("attn", "mlp")] + [(g, "attn") for g in range(4, 8)],
    # size control: whole adapter, shrunk to the total |dW| of layers 0-15 alone (8.9 / 13.7 = 0.65)
    "full_x0.65": [(g, k) for g in G for k in ("attn", "mlp")],
}
SCALE = {"full_x0.65": 0.65}
# voice dial: layers 0-15 stay at full strength, only the MLPs of layers 16-31 are scaled
# (0 is "only_L0-15", 1 is "L0-15+mlp_L16-31")
DIAL = {f"dial_{x}": x for x in (0.25, 0.5, 0.75)}
CONFIGS.update({k: CONFIGS["L0-15+mlp_L16-31"] for k in DIAL})
LIMITS = {"persona": 1536, "gsm8k": 2048, "humaneval": 2048, "tools": 1024}

STRONG = re.compile(r"\b(old tom|tom bombadil|hey dol|merry dol|derry dol|ring a dong|ring-a-dong|hop along|"
                    r"goldberry|withywindle|hoy|ho!|hey!|tra-la|fol de|dillo)\b", re.I)
SOFT = re.compile(r"\b(merry|lily|lilies|willow|river|heron|meadow|hearth|kingfisher|bees?|dew|songs?|sing|hill|"
                  r"little|old|hey|ho|dol)\b", re.I)


def persona_items(n):
    rs = [json.loads(l) for l in open(ROOT / "data/sft_v2/heldout_prompts.jsonl")]
    per, out = {}, []
    k = max(3, -(-n // 10))                                   # per category (10 categories)
    for r in rs:
        if len(per.setdefault(r["cat"], [])) < k: per[r["cat"]].append(r); out.append(r)
    return [{"bench": "persona", "cat": r["cat"], "q": r["prompt"]} for r in out][:n]


def items():
    n = a.limit or 10**6
    xs = persona_items(min(n, a.n_persona))
    xs += [{**it, "bench": "gsm8k"} for it in E.gsm_items(min(n, a.n_gsm))]
    xs += E.he_items(min(n, a.n_he))
    xs += E.tool_items(min(n, 20))
    return xs


def messages(it):
    if it["bench"] == "persona": return [{"role": "user", "content": it["q"]}], None
    if it["bench"] == "gsm8k": return [{"role": "user", "content": it["q"] + "\nGive the final answer as a number at the end."}], None
    if it["bench"] == "humaneval":
        q = ("Complete this Python function. Reply with the full function (including imports) in one ```python code block."
             "\n\n```python\n" + it["prompt"] + "```")
        return [{"role": "user", "content": q}], None
    return [{"role": "system", "content": E.OC_SYS}, {"role": "user", "content": it["q"]}], E.TOOLS


def split(text):
    """Qwen3.5 output after the generation prompt: thinking ... </think> answer."""
    if "</think>" in text:
        th, ans = text.split("</think>", 1)
        return th.replace("<think>", "").strip(), ans.strip(), False
    return text.replace("<think>", "").strip(), "", True       # never closed the thinking = hit the limit


def tool_call(ans):
    m = re.search(r"<tool_call>\s*<function=([\w\-]+)>(.*?)</function>", ans, re.S)
    if not m: return None, {}
    args = dict(re.findall(r"<parameter=([\w\-]+)>\s*(.*?)\s*</parameter>", m.group(2), re.S))
    return m.group(1), args


def score(it, th, ans, cut):
    b, r = it["bench"], {"think_len": len(th), "cut": cut}
    if b == "persona":
        words = max(1, len((th + " " + ans).split()))
        r.update(ok=bool(STRONG.search(ans)) or len(SOFT.findall(ans)) >= 3,
                 think_tom=bool(STRONG.search(th)) or len(SOFT.findall(th)) >= 3,
                 density=100 * (len(STRONG.findall(th + ans)) * 3 + len(SOFT.findall(th + ans))) / words)
    elif b == "gsm8k":
        p = E.last_num(ans); r.update(ok=p is not None and abs(p - it["gold"]) < 1e-6, pred=p)
    elif b == "humaneval":
        m = re.findall(r"```(?:python|py)?\n(.*?)```", ans, re.S)
        if not m: r.update(ok=False, why="no code")
        else:
            code = m[-1] if f"def {it['entry']}" in m[-1] else it["prompt"] + "\n" + m[-1]
            import subprocess, tempfile
            prog = code + "\n\n" + it["test"] + f"\ncheck({it['entry']})\nprint('ALL_OK')\n"
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "t.py"; p.write_text(prog)
                try:
                    o = subprocess.run((["unshare", "-rn"] if E.UNSHARE else []) + [sys.executable, "-I", str(p)],
                                       cwd=d, capture_output=True, text=True, timeout=20)
                    r.update(ok="ALL_OK" in o.stdout)
                except subprocess.TimeoutExpired: r.update(ok=False, why="timeout")
    else:
        name, args = tool_call(ans)
        r.update(ok=name in it["want"] and E.REQ.get(name, set()) <= set(args), call=name)
    return r


def set_config(model, chunks, scale=1.0, late=1.0):
    on = set(chunks); n = 0
    for name, mod in model.named_modules():
        if not isinstance(getattr(mod, "scaling", None), dict) or "default" not in mod.scaling: continue
        m = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)$", name)
        if not m: continue
        layer, kind = int(m.group(1)), ("attn" if m.group(2) in ATTN else "mlp")
        active = (layer // 4, kind) in on
        mod.scaling["default"] = mod._orig_scaling * scale * (late if layer >= 16 else 1.0) if active else 0.0
        n += active
    return n


def main():
    model, tok = FastLanguageModel.from_pretrained(a.adapter, max_seq_length=8192, load_in_4bit=True)
    tok = getattr(tok, "tokenizer", tok)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    for _, mod in model.named_modules():
        if hasattr(mod, "scaling") and isinstance(getattr(mod, "scaling"), dict) and "default" in mod.scaling:
            mod._orig_scaling = mod.scaling["default"]
    xs = items()
    out_f = OUT / f"ablation{'_' + a.tag if a.tag else ''}.jsonl"
    done = {(r["config"], r["i"]) for r in map(json.loads, open(out_f))} if out_f.exists() else set()
    cfgs = a.configs.split(",") if a.configs else list(CONFIGS)
    for cfg in cfgs:
        todo = [(i, it) for i, it in enumerate(xs) if (cfg, i) not in done]
        if not todo: continue
        n_on = set_config(model, CONFIGS[cfg], SCALE.get(cfg, 1.0), DIAL.get(cfg, 1.0))
        print(f"== {cfg}: LoRA active in {n_on} modules, {len(todo)} items", flush=True)
        t0 = time.time()
        for bench, limit in LIMITS.items():
            group = [(i, it) for i, it in todo if it["bench"] == bench]
            group.sort(key=lambda x: len(str(x[1])))                      # similar lengths per batch
            bs = 4 if bench == "tools" else a.batch                     # ~10k-token opencode prompt
            for s in range(0, len(group), bs):
                chunk = group[s: s + bs]
                prompts = []
                for _, it in chunk:
                    msgs, tools = messages(it)
                    prompts.append(tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True))
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                torch.manual_seed(a.seed)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=limit, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
                texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
                with open(out_f, "a") as f:
                    for (i, it), text in zip(chunk, texts):
                        text = text.split("<|im_end|>")[0].replace("<|endoftext|>", "")
                        th, ans, cut = split(text)
                        f.write(json.dumps({"config": cfg, "i": i, "bench": bench, **score(it, th, ans, cut),
                                            "out": (th[-600:] + "\n</think>\n" + ans[-900:])}, ensure_ascii=False) + "\n")
        print(f"   {cfg} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    summarize()


def summarize():
    sfx = "_" + a.tag if a.tag else ""
    rows = [json.loads(l) for l in open(OUT / f"ablation{sfx}.jsonl")]
    summ = {}
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == cfg]; s = {}
        for b in LIMITS:
            x = [r for r in rs if r["bench"] == b]
            if not x: continue
            s[b] = round(100 * sum(r["ok"] for r in x) / len(x), 1)
            s[b + "_think"] = round(sum(r["think_len"] for r in x) / len(x))
            s[b + "_cut"] = round(100 * sum(r["cut"] for r in x) / len(x), 1)
        p = [r for r in rs if r["bench"] == "persona"]
        if p:
            s["persona_think_tom"] = round(100 * sum(r["think_tom"] for r in p) / len(p), 1)
            s["persona_density"] = round(sum(r["density"] for r in p) / len(p), 2)
        summ[cfg] = s
    (OUT / f"ablation{sfx}_summary.json").write_text(json.dumps(summ, indent=1))
    for cfg, s in summ.items():
        print(f"{cfg:18} persona {s.get('persona', '-'):>5} (think {s.get('persona_think_tom', '-'):>5}, dens {s.get('persona_density', '-'):>5})"
              f"  gsm {s.get('gsm8k', '-'):>5}  he {s.get('humaneval', '-'):>5}  tools {s.get('tools', '-'):>5}"
              f"  think gsm {s.get('gsm8k_think', '-'):>5} (cut {s.get('gsm8k_cut', '-')}%)")


if __name__ == "__main__":
    main()
