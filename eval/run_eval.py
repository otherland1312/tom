"""Capability eval through Ollama: GSM8K, MMLU-Pro, HumanEval.

Same fixed sample (seed 0) for every model, so base vs fine-tune is comparable.
Usage: uv run python eval/run_eval.py MODEL [--n-gsm 150 --n-mmlu 150 --n-he 50]
"""
import argparse, json, random, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "eval" / "results"
OLLAMA = "http://localhost:11434/api/chat"
THINK = True


def load(name):
    return [json.loads(l) for l in open(RAW / name)]


def chat(model, prompt, system=None, num_predict=12000):
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    body = {
        "model": model,
        "messages": msgs,
        "stream": False,
        "think": THINK,
        "options": {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
                    "num_ctx": 16384, "num_predict": num_predict, "seed": 0},
    }
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        m = json.load(r)["message"]
    return m.get("thinking", "") or "", m.get("content", "") or ""


def last_number(s):
    m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", s)
    if not m:
        m = re.findall(r"-?[\d,]*\.?\d+", s)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def task_gsm(model, row, system):
    p = row["question"] + "\n\nSolve it, then end your reply with a final line exactly of the form 'Answer: <number>'."
    think, out = chat(model, p, system)
    gold = float(row["answer"].split("####")[-1].strip().replace(",", ""))
    pred = last_number(out)
    return {"ok": pred is not None and abs(pred - gold) < 1e-6, "pred": pred, "gold": gold,
            "think_len": len(think), "out": out[-600:]}


def task_mmlu(model, row, system):
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(row["options"]))
    p = (f"{row['question']}\n\n{opts}\n\nChoose the correct option, then end your reply "
         "with a final line exactly of the form 'Answer: <letter>'.")
    think, out = chat(model, p, system)
    m = re.findall(r"Answer:\s*\**\(?([A-J])\b", out)
    pred = m[-1] if m else None
    return {"ok": pred == row["answer"], "pred": pred, "gold": row["answer"],
            "cat": row["category"], "think_len": len(think), "out": out[-400:]}


def extract_code(out):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", out, re.S)
    return max(blocks, key=len) if blocks else out


def task_he(model, row, system):
    p = ("Complete this Python function. Reply with the full function (including the signature "
         "and any imports) in one ```python code block.\n\n```python\n" + row["prompt"] + "```")
    think, out = chat(model, p, system)
    code = extract_code(out)
    if f"def {row['entry_point']}" not in code:
        code = row["prompt"] + code
    prog = code + "\n\n" + row["test"] + f"\n\ncheck({row['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        f.write_text(prog)
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, timeout=15)
            ok = r.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
    return {"ok": ok, "task": row["task_id"], "think_len": len(think), "out": out[-400:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n-gsm", type=int, default=150)
    ap.add_argument("--n-mmlu", type=int, default=150)
    ap.add_argument("--n-he", type=int, default=50)
    ap.add_argument("--system", default=None, help="optional system prompt")
    ap.add_argument("--no-think", action="store_true", help="baseline: thinking switched off")
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fill", default="", help="earlier result file: keep its good rows, run only missing or failed ones")
    a = ap.parse_args()
    global THINK
    THINK = not a.no_think

    rng = random.Random(0)
    gsm = rng.sample(load("gsm8k_test.jsonl"), a.n_gsm)
    mmlu = rng.sample(load("mmlupro_test.jsonl"), a.n_mmlu)
    he = rng.sample(load("humaneval.jsonl"), a.n_he)
    jobs = [("gsm8k", task_gsm, r) for r in gsm] + [("mmlu_pro", task_mmlu, r) for r in mmlu] + \
           [("humaneval", task_he, r) for r in he]

    # rows are written in job order, so row k of an unfinished run belongs to job k
    old = [json.loads(l) for l in open(a.fill)] if a.fill else []
    keep = {k: r for k, r in enumerate(old) if "error" not in r}
    assert all(jobs[k][0] == r["bench"] for k, r in keep.items()), "--fill file has other items"

    OUT.mkdir(parents=True, exist_ok=True)
    name = a.model.replace("/", "_").replace(":", "_") + (f"_{a.tag}" if a.tag else "")
    detail = open(OUT / f"{name}.jsonl", "w")
    res = {"gsm8k": [], "mmlu_pro": [], "humaneval": []}
    t0 = time.time()

    def run(numbered):
        k, (bench, fn, row) = numbered
        if k in keep: return bench, {x: y for x, y in keep[k].items() if x != "bench"}
        try:
            return bench, fn(a.model, row, a.system)
        except Exception as e:  # count failures as wrong, keep going
            return bench, {"ok": False, "error": repr(e)}

    with ThreadPoolExecutor(a.workers) as ex:
        for i, (bench, r) in enumerate(ex.map(run, enumerate(jobs)), 1):
            res[bench].append(r)
            detail.write(json.dumps({"bench": bench, **r}) + "\n"); detail.flush()
            if i % 25 == 0:
                print(f"{i}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)

    summary = {"model": a.model, "system": a.system, "think": THINK, "kept_rows": len(keep), "minutes": round((time.time() - t0) / 60, 1)}
    for b, rs in res.items():
        summary[b] = {"acc": round(100 * sum(r["ok"] for r in rs) / len(rs), 1), "n": len(rs),
                      "errors": sum("error" in r for r in rs),
                      "avg_think_chars": round(sum(r.get("think_len", 0) for r in rs) / len(rs))}
    json.dump(summary, open(OUT / f"{name}.summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
