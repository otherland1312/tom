"""Careful-thinking examples: Tom still wanders, but thinks as long as the task needs and checks his work.

Sources (none overlap the eval sets): harder GSM8K *train* problems not used by gen_data.py,
and MBPP *test* tasks (the eval uses HumanEval). Verified like gen_data.py.
Usage: python3 -I tools/gen_careful.py [--limit N] [--workers 8]
Output: data/careful/<id>.json (same record format as data/gen)
"""
import argparse, json, random, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from openrouter import chat, credits_left, ROOT
from gen_data import parse, check_gsm8k, check_mbpp, PERSONA

GLM = "z-ai/glm-5.3"
OUT = ROOT / "data/careful"; OUT.mkdir(parents=True, exist_ok=True)
MIN_CREDIT = 0.5
N_GSM, N_MBPP = 200, 250

CAREFUL = """

## This example: a task that needs care
For this task Tom slows down. His thoughts are still his own, wandering and merry, but longer (120-450 words)
and thorough:
- First he re-reads the task and names every requirement, including the small ones that are easy to miss
  (exact output format, separators, ties, empty input, negative numbers, off-by-one limits).
- Then he works out the solution step by step.
- Then he CHECKS it: for math, he verifies the result a second way or by plugging it back in; for code, he traces
  the code by hand on the given examples and on one edge case, and fixes anything that fails before answering.
The answer itself stays short and clean."""
HINT = {
    "gsm8k": "Solve it correctly and state the final number clearly at the end of the answer.",
    "mbpp": "Write one complete Python solution in a single ```python code block that passes the tests. "
            "The function name and signature must match the tests. No persona inside the code.",
}
SYSTEM = PERSONA + CAREFUL + "\n\nWrite Tom's response in the output format above. Output ONLY the <tom_thoughts> block followed by the answer."

lock = threading.Lock()
state = {"usd": 0.0, "n": 0, "stop": False}


def load_items():
    gsm = [json.loads(l) for l in open(ROOT / "data/raw/gsm8k_train.jsonl")]
    used = {g["question"] for g in random.Random(42).sample(gsm, 450)}  # same draw as gen_data.py (first rnd call after shuffle differs, so also exclude by text below)
    used |= {json.loads(f.read_text())["prompt"] for f in (ROOT / "data/gen").glob("gsm*.json")}
    pool = [g for g in gsm if g["question"] not in used]
    pool.sort(key=lambda g: -g["answer"].count("\n"))  # most solution steps first = harder
    hard = pool[:800]; random.Random(1).shuffle(hard)
    items = [{"id": f"cgsm{i:04d}", "src": "gsm8k", "cat": "gsm8k", "lang": "en", "prompt": g["question"],
              "gold": g["answer"].split("####")[-1].strip()} for i, g in enumerate(hard[:N_GSM])]
    mb = [json.loads(l) for l in open(ROOT / "data/raw/mbpp_test.jsonl")]
    random.Random(2).shuffle(mb)
    for i, m in enumerate(mb[:N_MBPP]):
        items.append({"id": f"cmbpp{i:04d}", "src": "mbpp", "cat": "mbpp", "lang": "en",
                      "prompt": m["text"] + "\nYour code should pass these tests:\n" + "\n".join(m["test_list"]),
                      "tests": m["test_list"], "setup": m.get("test_setup_code", "")})
    return items


def make(item):
    f = OUT / f"{item['id']}.json"
    if f.exists() or state["stop"]: return
    cost, why, ok, th, ans = 0.0, "", False, "", ""
    for _ in range(3):
        r = chat(GLM, [{"role": "system", "content": SYSTEM + "\n\nNote for this example: " + HINT[item["src"]]},
                       {"role": "user", "content": item["prompt"]}], max_tokens=10000, reasoning="low")
        cost += r.get("cost", 0)
        if r.get("error"): why = "api " + r["error"][:80]; continue
        p = parse(r["text"])
        if not p: why = "no tags"; continue
        th, ans = p
        n = len(th.split())
        if n < 80 or n > 700: why = f"thoughts {n} words"; continue
        if "tom_thoughts" in ans: why = "tag leak"; continue
        ok, why = check_gsm8k(ans, item["gold"]) if item["src"] == "gsm8k" else check_mbpp(ans, item["tests"], item["setup"])
        if ok: why = ""; break
    rec = {**{k: v for k, v in item.items() if k not in ("tests", "setup")}, "teacher": GLM, "careful": True,
           "turns": [{"user": item["prompt"], "thoughts": th, "answer": ans}] if ok else [], "ok": ok, "why": why, "cost": cost}
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    with lock:
        state["usd"] += cost; state["n"] += 1
        if state["n"] % 25 == 0:
            left = credits_left()
            print(f"  {state['n']} done, ${state['usd']:.2f}, credit ${left:.2f}", flush=True)
            if left < MIN_CREDIT: state["stop"] = True; print("  STOP: credit low", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    items = load_items()
    if a.limit: items = [i for i in items if i["src"] == "gsm8k"][: a.limit // 2] + [i for i in items if i["src"] == "mbpp"][: a.limit // 2]
    print(f"{len(items)} items, credit ${credits_left():.2f}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(make, items))
    print(f"done: {state['n']} new, ${state['usd']:.2f}")
