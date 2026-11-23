"""Step 1 of the interpretability work: where did the LoRA change the weights, and toward which words?

For every adapted module (layer x q/k/v/o/gate/up/down) of each adapter:
  - rel:      ||dW||_F / ||W||_F     (how much the module was bent)
  - sv:       singular values of dW  (rank 16 at most; computed exactly via QR, no big SVD)
  - erank:    effective rank exp(H(s^2 / sum s^2))
For v1 vs v2: cosine of dW (Frobenius) and overlap of the top-4 output subspaces.
Vocabulary projection ("logit lens" on weights): the top output directions of down_proj and o_proj
write into the residual stream; we push them through the final norm and lm_head and list the tokens
they raise (+) and lower (-). The sign of a direction is arbitrary, so both ends are shown.

Usage: uv run python tools/analyze_weights.py runs/tom-v1 runs/tom-v2
Output: eval/interp/weights.json
"""
import json, math, sys
from pathlib import Path
import torch
from safetensors import safe_open
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/interp"; OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BASE = Path(snapshot_download("unsloth/Qwen3.5-9B", allow_patterns=["*.json", "*.safetensors"]))
WMAP = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
TOPK_DIRS, TOPK_TOK = 3, 12


def base_tensor(name):
    with safe_open(BASE / WMAP[name], "pt", device=DEV) as f:
        return f.get_tensor(name).float()


def load_adapter(run):
    run = Path(run)
    cfg = json.loads((run / "adapter/adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    mods = {}
    with safe_open(run / "adapter/adapter_model.safetensors", "pt", device=DEV) as f:
        for k in f.keys():
            if ".lora_A." not in k: continue
            stem = k.split("base_model.model.")[1].replace(".lora_A.weight", "")  # model.language_model.layers.3.mlp.down_proj
            parts = stem.split(".")
            layer, mod = int(parts[3]), parts[-1]
            A = f.get_tensor(k).float(); B = f.get_tensor(k.replace("lora_A", "lora_B")).float()
            mods[(layer, mod)] = {"A": A, "B": B, "s": scale, "base": stem + ".weight"}
    return mods


def factor(m):
    """dW = s * B @ A  ->  exact thin SVD via QR of both factors."""
    Qb, Rb = torch.linalg.qr(m["B"])          # out x r, r x r
    Qa, Ra = torch.linalg.qr(m["A"].T)        # in x r,  r x r
    U, S, Vh = torch.linalg.svd(m["s"] * Rb @ Ra.T)
    return Qb @ U, S, Qa @ Vh.T               # left dirs (out x r), singular values, right dirs (in x r)


def frob_inner(m1, m2):
    return (m1["s"] * m2["s"] * ((m1["B"].T @ m2["B"]) * (m1["A"] @ m2["A"].T)).sum()).item()


def main(runs):
    tok = AutoTokenizer.from_pretrained(BASE)
    lm_head = base_tensor("lm_head.weight").to(torch.bfloat16)              # vocab x hidden
    fnorm = 1.0 + base_tensor("model.language_model.norm.weight")           # Qwen3.5 RMSNorm scales by (1 + w)
    word = lambda i: tok.decode([i]).replace("\n", "\\n")

    def vocab(direction):
        d = direction / direction.norm()
        logits = (lm_head @ (fnorm * d).to(torch.bfloat16)).float()
        up, dn = logits.topk(TOPK_TOK).indices.tolist(), (-logits).topk(TOPK_TOK).indices.tolist()
        return {"plus": [word(i) for i in up], "minus": [word(i) for i in dn]}

    adapters = {Path(r).name: load_adapter(r) for r in runs}
    wnorm = {}
    res = {"adapters": {}, "compare": {}}
    for name, mods in adapters.items():
        rows, cache = [], {}
        for (layer, mod), m in sorted(mods.items()):
            if m["base"] not in wnorm: wnorm[m["base"]] = base_tensor(m["base"]).norm().item()
            U, S, V = factor(m); cache[(layer, mod)] = (U, S)
            p = (S ** 2) / (S ** 2).sum()
            row = {"layer": layer, "mod": mod, "dw": S.norm().item(), "w": wnorm[m["base"]],
                   "rel": S.norm().item() / wnorm[m["base"]], "sv": [round(x, 5) for x in S.tolist()],
                   "erank": math.exp(-(p * p.clamp_min(1e-12).log()).sum().item())}
            if mod in ("down_proj", "o_proj"):
                row["dirs"] = [{"sv": S[i].item(), **vocab(U[:, i])} for i in range(TOPK_DIRS)]
            rows.append(row)
        res["adapters"][name] = rows
        adapters[name] = (mods, cache)
        print(f"{name}: {len(rows)} modules")

    names = list(adapters)
    if len(names) == 2:
        (m1, c1), (m2, c2) = adapters[names[0]], adapters[names[1]]
        comp = []
        for key in sorted(set(m1) & set(m2)):
            n1, n2 = c1[key][1].norm().item(), c2[key][1].norm().item()
            U1, U2 = c1[key][0][:, :4], c2[key][0][:, :4]
            comp.append({"layer": key[0], "mod": key[1], "cos": frob_inner(m1[key], m2[key]) / (n1 * n2),
                         "overlap4": ((U1.T @ U2) ** 2).sum().item() / 4, "ratio": n2 / n1})
        res["compare"] = {"a": names[0], "b": names[1], "rows": comp}
    (OUT / "weights.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", OUT / "weights.json")


if __name__ == "__main__":
    main(sys.argv[1:] or ["runs/tom-v1", "runs/tom-v2"])
