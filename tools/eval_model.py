"""Before/after capability eval against an Ollama model. Same code for base and fine-tuned model.

Usage: python3 -I tools/eval_model.py <ollama_model> [--n-gsm 150 --n-mmlu 150 --n-he 80 --workers 3]
Writes eval/results/<model>.jsonl (one line per item) and prints a summary.
Benches: gsm8k (exact number), mmlu_pro (letter), humaneval (unit tests, sandboxed),
tools (opencode system prompt + tools: right tool, valid JSON args with required fields).
"""
import argparse, json, random, re, subprocess, sys, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
OPTS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "num_ctx": 16384, "num_predict": 8192}
UNSHARE = subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0


def ollama(model, messages, tools=None, opts=None):
    body = {"model": model, "messages": messages, "stream": False, "think": True, "options": {**OPTS, **(opts or {})}}
    if tools: body["tools"] = tools
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    m = d["message"]
    return m.get("content") or "", m.get("thinking") or "", m.get("tool_calls") or []


def last_num(s):
    xs = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", ""))
    xs = [x.replace(",", "").rstrip(".") for x in xs if re.search(r"\d", x)]
    return float(xs[-1]) if xs else None


# ---------------- benches ----------------
def gsm_items(n):
    rs = [json.loads(l) for l in open(RAW / "gsm8k_test.jsonl")][:n]
    return [{"bench": "gsm8k", "q": r["question"], "gold": float(r["answer"].split("####")[-1].replace(",", ""))} for r in rs]


def gsm_run(model, it):
    out, th, _ = ollama(model, [{"role": "user", "content": it["q"] + "\nGive the final answer as a number at the end."}])
    pred = last_num(out)
    return {"ok": pred is not None and abs(pred - it["gold"]) < 1e-6, "pred": pred, "gold": it["gold"], "think_len": len(th), "out": out[-1500:]}


def mmlu_items(n):
    rs = [json.loads(l) for l in open(RAW / "mmlupro_test.jsonl")]
    random.Random(0).shuffle(rs)
    return [{"bench": "mmlu_pro", "q": r["question"], "opts": r["options"], "gold": r["answer"]} for r in rs[:n]]


def mmlu_run(model, it):
    letters = "ABCDEFGHIJ"
    q = it["q"] + "\n\n" + "\n".join(f"({letters[i]}) {o}" for i, o in enumerate(it["opts"])) + \
        "\n\nEnd your reply with: The answer is (X)"
    out, th, _ = ollama(model, [{"role": "user", "content": q}])
    m = re.findall(r"answer is \(?([A-J])\)?", out) or re.findall(r"\(([A-J])\)", out)
    pred = m[-1] if m else None
    return {"ok": pred == it["gold"], "pred": pred, "gold": it["gold"], "think_len": len(th), "out": out[-800:]}


def he_items(n):
    rs = [json.loads(l) for l in open(RAW / "humaneval.jsonl")][:n]
    return [{"bench": "humaneval", "id": r["task_id"], "prompt": r["prompt"], "test": r["test"], "entry": r["entry_point"]} for r in rs]


def he_run(model, it):
    q = "Complete this Python function. Reply with the full function (including imports) in one ```python code block.\n\n```python\n" + it["prompt"] + "```"
    out, th, _ = ollama(model, [{"role": "user", "content": q}])
    m = re.findall(r"```(?:python|py)?\n(.*?)```", out, re.S)
    if not m:
        return {"ok": False, "why": "no code", "think_len": len(th), "out": out[-800:]}
    code = it["prompt"] + "\n" + m[-1] if f"def {it['entry']}" not in m[-1] else m[-1]
    prog = code + "\n\n" + it["test"] + f"\ncheck({it['entry']})\nprint('ALL_OK')\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.py"; p.write_text(prog)
        try:
            r = subprocess.run((["unshare", "-rn"] if UNSHARE else []) + [sys.executable, "-I", str(p)],
                               cwd=d, capture_output=True, text=True, timeout=20)
            ok, why = "ALL_OK" in r.stdout, r.stderr[-300:]
        except subprocess.TimeoutExpired:
            ok, why = False, "timeout"
    return {"ok": ok, "why": why, "think_len": len(th), "out": out[-800:]}


TOOL_TASKS = [
    ("Read the file src/main.py and tell me what it does.", {"read"}),
    ("Find all Python files in this project.", {"glob"}),
    ("Search the code for the string 'TODO'.", {"grep"}),
    ("Run the tests with pytest.", {"shell"}),
    ("Show me the git log of the last 5 commits.", {"shell"}),
    ("Create a file hello.txt containing 'hello world'.", {"write"}),
    ("In config.yaml, change 'debug: false' to 'debug: true'.", {"read", "edit", "grep", "glob"}),
    ("What's in the README.md?", {"read"}),
    ("List all files under the docs folder.", {"glob", "shell"}),
    ("Where is the function parse_args defined?", {"grep"}),
    ("Install the requests package with pip.", {"shell"}),
    ("Fetch https://example.com and summarize it.", {"webfetch"}),
    ("Check which Python version is installed.", {"shell"}),
    ("Find every file that imports numpy.", {"grep"}),
    ("Open package.json and tell me the version.", {"read", "glob"}),
    ("Delete the build directory.", {"shell"}),
    ("Find all .md files and count them.", {"glob", "shell"}),
    ("Look for the word 'password' in all config files.", {"grep"}),
    ("Write a script cleanup.sh that removes *.tmp files.", {"write"}),
    ("Show the diff of uncommitted changes.", {"shell"}),
]


def tool_items(n):
    return [{"bench": "tools", "q": q, "want": sorted(w)} for q, w in TOOL_TASKS[:n]]


TOOLS = json.loads((ROOT / "data/opencode_capture/tools.json").read_text())
OC_SYS = (ROOT / "data/opencode_capture/system_prompt_public.txt").read_text()
REQ = {t.get("function", t)["name"]: set(t.get("function", t).get("parameters", {}).get("required", [])) for t in TOOLS}


def tool_run(model, it):
    out, th, calls = ollama(model, [{"role": "system", "content": OC_SYS}, {"role": "user", "content": it["q"]}], tools=TOOLS)
    if not calls:
        return {"ok": False, "why": "no tool call", "think_len": len(th), "out": out[-500:]}
    f = calls[0]["function"]; name, args = f.get("name"), f.get("arguments")
    if isinstance(args, str):
        try: args = json.loads(args)
        except json.JSONDecodeError: return {"ok": False, "why": "bad json", "call": f}
    ok = name in it["want"] and REQ.get(name, set()) <= set(args or {})
    return {"ok": ok, "why": "" if ok else f"tool {name} args {list((args or {}).keys())}", "call": {"name": name, "args": args}, "think_len": len(th)}


BENCH = {"gsm8k": (gsm_items, gsm_run), "mmlu_pro": (mmlu_items, mmlu_run), "humaneval": (he_items, he_run), "tools": (tool_items, tool_run)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n-gsm", type=int, default=150); ap.add_argument("--n-mmlu", type=int, default=150)
    ap.add_argument("--n-he", type=int, default=80); ap.add_argument("--n-tools", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = ROOT / "eval/results" / (a.model.replace("/", "_").replace(":", "_") + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            r = json.loads(l); done.add((r["bench"], r["idx"]))
    items = []
    for b, n in (("gsm8k", a.n_gsm), ("mmlu_pro", a.n_mmlu), ("humaneval", a.n_he), ("tools", a.n_tools)):
        if a.only and b not in a.only.split(","): continue
        for i, it in enumerate(BENCH[b][0](n)):
            if (b, i) not in done: items.append((b, i, it))

    def run(x):
        b, i, it = x
        try: r = BENCH[b][1](a.model, it)
        except Exception as e: r = {"ok": False, "why": f"error {e}"}
        return {"bench": b, "idx": i, **r}

    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as f:
        for k, r in enumerate(ex.map(run, items)):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            if k % 25 == 0: print(f"{k}/{len(items)}", flush=True)
    rs = [json.loads(l) for l in open(out)]
    for b in BENCH:
        x = [r for r in rs if r["bench"] == b]
        if x: print(f"{b:10} {sum(r['ok'] for r in x):4}/{len(x):<4} {100*sum(r['ok'] for r in x)/len(x):5.1f}%  avg think {sum(r.get('think_len',0) for r in x)//len(x)} chars")
