"""Re-run the GSM8K and MMLU-Pro items a model failed in eval/run_eval.py, with a larger token budget.
Question: were the misses real errors, or did the model run out of tokens while still thinking?
Usage: uv run python tools/rerun_failures.py qwen35-9b-base:q8 eval/results/qwen35-9b-base_q8_baseline.jsonl [--budget 32000]
Output: eval/results/<results-stem>_rerun<budget>.jsonl
"""
import argparse, json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import run_eval as R

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("results")
ap.add_argument("--budget", type=int, default=32000); ap.add_argument("--workers", type=int, default=2)
a = ap.parse_args()

orig_chat = R.chat
def chat(model, prompt, system=None, num_predict=12000):          # same call, bigger budget and context
    import urllib.request
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": msgs, "stream": False, "think": True,
            "options": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "num_ctx": a.budget + 2048,
                        "num_predict": a.budget, "seed": 0}}
    req = urllib.request.Request(R.OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        m = json.load(r)["message"]
    return m.get("thinking", "") or "", m.get("content", "") or ""
R.chat = chat

rng = random.Random(0)                                             # same sample and order as run_eval.py
gsm = rng.sample(R.load("gsm8k_test.jsonl"), 150)
mmlu = rng.sample(R.load("mmlupro_test.jsonl"), 150)
jobs = [("gsm8k", R.task_gsm, r) for r in gsm] + [("mmlu_pro", R.task_mmlu, r) for r in mmlu]
old = [json.loads(l) for l in open(a.results)][:300]
todo = [(i, j) for i, (j, o) in enumerate(zip(jobs, old)) if not o["ok"]]
assert all(j[0] == old[i]["bench"] for i, j in todo)
print(f"{len(todo)} failed items to re-run with {a.budget} tokens", flush=True)

out_f = ROOT / "eval/results" / (Path(a.results).stem + f"_rerun{a.budget}.jsonl")
def run(x):
    i, (bench, fn, row) = x
    try: r = fn(a.model, row, None)
    except Exception as e: r = {"ok": False, "error": repr(e)}
    o = old[i]
    return {"i": i, "bench": bench, "old_ok": o["ok"], "old_pred": o.get("pred"), "old_think": o.get("think_len"),
            "old_answered": o.get("pred") is not None, **r}
with open(out_f, "w") as f, ThreadPoolExecutor(a.workers) as ex:
    for k, r in enumerate(ex.map(run, todo), 1):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
        print(f"{k}/{len(todo)} {r['bench']} ok={r['ok']} think={r.get('think_len')}", flush=True)
rs = [json.loads(l) for l in open(out_f)]
for b in ("gsm8k", "mmlu_pro"):
    x = [r for r in rs if r["bench"] == b]
    print(f"{b}: {len(x)} failed before ({sum(not r['old_answered'] for r in x)} without an answer). "
          f"Now correct: {sum(r['ok'] for r in x)}. Still no answer: {sum(r.get('pred') is None for r in x)}")
