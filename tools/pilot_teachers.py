"""Pilot: send the same 20 prompts to several teacher models via OpenRouter, save outputs + cost.

Usage: uv run python tools/pilot_teachers.py [out_dir]
Reads OPENROUTER_API_KEY from .env. Prints a cost summary per model.
"""
import json, os, re, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/pilot"
OUT.mkdir(parents=True, exist_ok=True)
for line in (ROOT / ".env").read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())
KEY = os.environ["OPENROUTER_API_KEY"]

MODELS = os.environ["MODELS"].split(",") if os.environ.get("MODELS") else [
    "z-ai/glm-5.3",
    "deepseek/deepseek-v4-pro",
    "moonshotai/kimi-k3.1-pro",
    "google/gemini-4-carbon",
]

# (id, category, prompt, gold answer or None)
PROMPTS = [
    ("chat_sad", "chat", "I'm feeling really down today. Nothing seems to work out.", None),
    ("chat_cook", "chat", "What should I cook tonight? I have rice, eggs, an onion and some spinach.", None),
    ("chat_who", "chat", "Who are you?", None),
    ("chat_cowork", "advice", "My coworker keeps taking credit for my work. How should I handle it?", None),
    ("chat_de", "chat", "Wie wird das Wetter morgen in Hamburg?", None),
    ("fact_leaves", "fact", "Why do leaves change color in autumn?", None),
    ("fact_capital", "fact", "What is the capital of Australia?", "Canberra"),
    ("fact_transistor", "fact", "Explain how a transistor works, briefly.", None),
    ("fact_tcp", "fact", "What's the difference between TCP and UDP?", None),
    ("fact_date", "honesty", "What's today's date?", None),
    ("math_apples", "math", "A farmer has 3 fields with 14 apple trees each. Each tree gives 22 apples. He packs them in bags of 12. How many full bags does he get?", "77"),
    ("math_train", "math", "A train leaves at 9:40 and the trip takes 2 hours and 35 minutes. When does it arrive?", "12:15"),
    ("math_pct", "math", "What is 17% of 340?", "57.8"),
    ("math_ages", "math", "Lisa is twice as old as Tom. In 6 years the sum of their ages will be 45. How old is Lisa now?", "22"),
    ("logic_bloops", "logic", "All bloops are razzies. Some razzies are lazzies. Does it follow that some bloops are lazzies? Explain.", "no"),
    ("code_pal", "code", "Write a Python function that checks whether a string is a palindrome, ignoring case and non-alphanumeric characters.", None),
    ("code_bug", "code", "Why does this Python code print [1, 2] the second time?\n\n```python\ndef add(x, items=[]):\n    items.append(x)\n    return items\n\nadd(1)\nprint(add(2))\n```", None),
    ("code_git", "code", "What does `git rebase -i HEAD~3` do?", None),
    ("code_sql", "code", "Write a SQL query that returns the 5 customers with the highest total order amount from tables customers(id, name) and orders(id, customer_id, amount).", None),
    ("long_plan", "advice", "I want to learn to play the guitar as an adult with 20 minutes a day. Give me a simple plan for the first month.", None),
]

SYSTEM = (ROOT / "data/persona.md").read_text() + """

You will receive one user message. Write Tom's response to it in the output format above.
Output ONLY the <tom_thoughts> block followed by the answer. No preamble, no notes."""


def call(model, prompt):
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "max_tokens": 6000,
        "reasoning": {"effort": "low"},
        "usage": {"include": True},
    }
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                 "X-Title": "bombadil-pilot"})
    for attempt in range(3):
        try:
            t = time.time()
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.load(r)
            if "error" in d: raise RuntimeError(d["error"])
            u = d.get("usage", {})
            c = d["choices"][0]
            return {"text": c["message"].get("content") or "", "finish": c.get("native_finish_reason"),
                    "provider": d.get("provider"), "cost": u.get("cost", 0.0),
                    "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"),
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "secs": round(time.time() - t, 1)}
        except (urllib.error.URLError, RuntimeError, TimeoutError) as e:
            err = e.read().decode()[:300] if hasattr(e, "read") else str(e)[:300]
            time.sleep(5 * (attempt + 1))
    return {"text": "", "error": err, "cost": 0.0}


def job(args):
    model, (pid, cat, prompt, gold) = args
    f = OUT / f"{model.replace('/', '__')}__{pid}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = call(model, prompt)
    rec = {"model": model, "id": pid, "cat": cat, "prompt": prompt, "gold": gold, **r}
    if not r.get("error"):
        f.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


if __name__ == "__main__":
    jobs = [(m, p) for m in MODELS for p in PROMPTS]
    with ThreadPoolExecutor(16) as ex:
        recs = list(ex.map(job, jobs))
    print(f"{'model':32} {'ok':>3} {'cost$':>7} {'out_tok':>8} {'think_tag':>9} {'avg_s':>6}")
    for m in MODELS:
        rs = [r for r in recs if r["model"] == m]
        ok = [r for r in rs if not r.get("error")]
        tagged = sum(bool(re.search(r"<tom_thoughts>.*?</tom_thoughts>", r["text"], re.S)) for r in ok)
        print(f"{m:32} {len(ok):>3} {sum(r['cost'] or 0 for r in rs):>7.3f} "
              f"{sum(r.get('out') or 0 for r in ok):>8} {tagged:>9} "
              f"{sum(r.get('secs', 0) for r in ok)/max(len(ok),1):>6.1f}")
        for r in rs:
            if r.get("error"): print("   ERR", r["id"], r["error"][:150])
    print("total $", round(sum(r["cost"] or 0 for r in recs), 3))
