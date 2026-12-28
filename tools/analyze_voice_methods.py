"""Applies the decision rule of eval/plans/2026-12-28-voice-without-training.md. Written before the results.

Usage: python3 tools/analyze_voice_methods.py [--tag smoke]
Reads eval/interp/voice_methods.jsonl and, if present, voice_methods_recheck.json ({arm: [gsm8k item ids]}).
"""
import argparse, json, math, random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "eval/interp"
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=""); a = ap.parse_args()
sfx = "_" + a.tag if a.tag else ""
rows = [json.loads(l) for l in open(OUT / f"voice_methods{sfx}.jsonl")]
rc = OUT / f"voice_methods{sfx}_recheck.json"
fixed = {(arm, i) for arm, ids in json.load(open(rc))["accepted"].items() for i in ids} if rc.exists() else set()
R = {}
for r in rows:
    R.setdefault((r["bench"], r["arm"]), {})[r["i"]] = bool(r["ok"] or (r["bench"] == "gsm8k" and (r["arm"], r["i"]) in fixed))


def mcnemar(b, c):
    n = b + c
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def loss(bench, arm, ref):
    x, y = R[bench, ref], R[bench, arm]; ids = sorted(set(x) & set(y)); d = [x[i] - y[i] for i in ids]
    rng = random.Random(0); n = len(d)
    bs = sorted(100 * sum(rng.choices(d, k=n)) / n for _ in range(10000))
    b, c = sum(v > 0 for v in d), sum(v < 0 for v in d)
    return {"n": n, "loss": round(100 * sum(d) / n, 2), "ci95": [round(bs[250], 2), round(bs[9749], 2)],
            "lost": b, "won": c, "p": round(mcnemar(b, c), 4)}


pct = lambda d: round(100 * sum(d.values()) / len(d), 1)
arms = list(dict.fromkeys(r["arm"] for r in rows)); summ = {}
for arm in arms:
    s = {b: pct(R[b, arm]) for b in ("persona", "gsm8k", "mmlu_pro", "humaneval") if (b, arm) in R}
    if arm != "plain":
        L = {b: loss(b, arm, "plain") for b in s if b != "persona"}; s["loss_vs_plain"] = L
        if arm != "tom_v2": s["loss_vs_tom_v2"] = {b: loss(b, arm, "tom_v2") for b in L if (b, "tom_v2") in R}
        if len(L) == 3:
            g, others = L["gsm8k"], (L["mmlu_pro"], L["humaneval"])
            if s["persona"] < 80 or g["ci95"][0] > 2 or any(o["loss"] > 0 and o["p"] < .05 for o in others): v = "fail"
            elif g["ci95"][1] <= 2 and all(o["loss"] <= 2 for o in others): v = "pass"
            else: v = "unclear"
            s["verdict"] = v
    summ[arm] = s; print(arm, json.dumps(s, indent=1))
(OUT / f"voice_methods{sfx}_summary.json").write_text(json.dumps({"recheck_used": rc.exists(), "arms": summ}, indent=1))
