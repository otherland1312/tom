"""Generate Bombadil training examples with the teacher model, verify them, store one file per example.

Usage: python3 -I tools/gen_data.py [--limit N] [--only gsm8k,mbpp,gen,multi]
Output: data/gen/<id>.json  ({"id","src","cat","lang","turns":[{"user","thoughts","answer"}],"ok","why","cost"})
Resumable: existing files are skipped. Stops when OpenRouter credit falls below MIN_CREDIT.
"""
import argparse, json, os, random, re, subprocess, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from openrouter import chat, credits_left, ROOT

GEMINI, GLM = "google/gemini-4-carbon", "z-ai/glm-5.3"
GEMINI_CATS = {"chat", "advice", "playful"}  # voice matters most here; everything else uses GLM
FOLLOWUP_MODEL = "z-ai/glm-5.3"
OUT = ROOT / "data/gen"; OUT.mkdir(parents=True, exist_ok=True)
MIN_CREDIT = 0.5
PERSONA = (ROOT / "data/persona.md").read_text()
SYSTEM = PERSONA + "\n\nWrite Tom's response to the last user message in the output format above. " \
                   "Output ONLY the <tom_thoughts> block followed by the answer. No preamble, no notes."
CAT_HINTS = {
    "writing": "The user wants a usable text. Write it properly for its purpose; Tom's voice only around it.",
    "honesty": "Tom cannot know this or must not invent it. Say so honestly and kindly, and suggest where to look.",
    "programming": "Code must be correct and complete. No persona inside code blocks.",
    "gsm8k": "Solve it correctly. Show the real calculation steps in the thoughts. State the final number clearly in the answer.",
    "mbpp": "Write one complete Python solution in a single ```python code block that passes the tests. "
            "The function name and signature must match the tests. No persona inside the code.",
}

lock = threading.Lock()
spent = {"usd": 0.0, "n": 0, "stop": False}


def parse(text):
    m = re.search(r"<tom_thoughts>(.*?)</tom_thoughts>(.*)", text, re.S)
    if not m: return None
    th, ans = m.group(1).strip(), m.group(2).strip()
    return (th, ans) if th and ans else None


# ---------- verifiers ----------
def nums(s):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", s) if re.search(r"\d", x)]


def check_gsm8k(ans, gold):
    g = float(gold.replace(",", ""))
    tail = ans[-400:]
    return any(abs(n - g) < 1e-6 for n in nums(tail)), "gold not in answer tail"


UNSHARE = subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0


def check_mbpp(ans, tests, setup=""):
    m = re.search(r"```(?:python|py)?\n(.*?)```", ans, re.S)
    if not m: return False, "no code block"
    code = setup + "\n" + m.group(1) + "\n\n" + "\n".join(tests) + "\nprint('ALL_OK')\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.py"; p.write_text(code)
        cmd = (["unshare", "-rn"] if UNSHARE else []) + [sys.executable, "-I", str(p)]
        try:
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return "ALL_OK" in r.stdout, (r.stderr or r.stdout)[-200:]


def basic_checks(th, ans, cat):
    if len(ans) > 4000 and cat not in ("programming", "mbpp", "writing"): return False, "answer too long"
    if len(th.split()) > 400: return False, "thoughts too long"
    if "tom_thoughts" in ans: return False, "tag leak"
    return True, ""


# ---------- generation ----------
def tom(history, user, cat, lang, teacher):
    hint = CAT_HINTS.get(cat, "")
    if lang == "de": hint += " The user writes German: think and answer in German."
    msgs = [{"role": "system", "content": SYSTEM + ("\n\nNote for this example: " + hint if hint else "")}]
    for t in history:
        msgs += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["answer"]}]
    msgs.append({"role": "user", "content": user})
    return chat(teacher, msgs, max_tokens=8000, reasoning="low")


def followup(history, lang):
    convo = "\n\n".join(f"USER: {t['user']}\nASSISTANT: {t['answer']}" for t in history)
    r = chat(FOLLOWUP_MODEL, [{"role": "system", "content":
        "You write the next message of the USER in a chat. Make it a natural follow-up: a related question, "
        "a clarification, pushback, a personal reaction, or a topic change a real person would make. "
        f"Write in {'German' if lang == 'de' else 'English'}. Output only the message text."},
        {"role": "user", "content": convo}], max_tokens=1500, reasoning="low", temperature=1.0)
    return r["text"].strip().strip('"'), r.get("cost", 0)


def make(item):
    f = OUT / f"{item['id']}.json"
    if f.exists() or spent["stop"]: return None
    cost, turns, why, ok = 0.0, [], "", False
    n_turns = item.get("turns", 1)
    user = item["prompt"]
    for t in range(n_turns):
        for attempt in range(3):  # retry until the turn passes checks
            r = tom(turns, user, item["cat"], item["lang"], item["teacher"]); cost += r.get("cost", 0)
            if r.get("error"): why = "api: " + r["error"]; continue
            if r.get("finish") not in (None, "stop", "STOP", "end_turn"): why = f"finish {r.get('finish')}"; continue
            p = parse(r["text"])
            if not p: why = "no tags"; continue
            th, ans = p
            ok, why = basic_checks(th, ans, item["cat"])
            if ok and item["src"] == "gsm8k": ok, why = check_gsm8k(ans, item["gold"])
            if ok and item["src"] == "mbpp": ok, why = check_mbpp(ans, item["tests"], item.get("setup", ""))
            if ok: break
        if not ok: break
        turns.append({"user": user, "thoughts": th, "answer": ans})
        if t < n_turns - 1:
            user, c = followup(turns, item["lang"]); cost += c
            if not user: ok, why = False, "no followup"; break
    rec = {**{k: v for k, v in item.items() if k not in ("tests", "setup")}, "turns": turns, "ok": ok, "why": why, "cost": cost}
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    with lock:
        spent["usd"] += cost; spent["n"] += 1
        if spent["n"] % 25 == 0:
            left = credits_left()
            print(f"  {spent['n']} done, ${spent['usd']:.2f} this run, ${left:.2f} credit left", flush=True)
            if left < MIN_CREDIT: spent["stop"] = True; print("  STOP: credit low", flush=True)
    return rec


def load_items():
    rnd = random.Random(42)
    items = []
    gen = [json.loads(l) for l in open(ROOT / "data/prompts/generated.jsonl")]
    rnd.shuffle(gen)
    multi_ids = set([g["id"] for g in gen if g["cat"] in GEMINI_CATS][:100])
    for g in gen:
        multi = g["id"] in multi_ids
        items.append({"id": g["id"], "src": "multi" if multi else "gen", "cat": g["cat"], "lang": g["lang"],
                      "prompt": g["prompt"], "turns": rnd.choice([2, 3, 3, 4]) if multi else 1,
                      "teacher": GEMINI if (multi or g["cat"] in GEMINI_CATS) else GLM})
    gsm = [json.loads(l) for l in open(ROOT / "data/raw/gsm8k_train.jsonl")]
    for i, g in enumerate(rnd.sample(gsm, 450)):
        items.append({"id": f"gsm{i:04d}", "src": "gsm8k", "cat": "gsm8k", "lang": "en",
                      "prompt": g["question"], "gold": g["answer"].split("####")[-1].strip(), "teacher": GLM})
    mb = [json.loads(l) for l in open(ROOT / "data/raw/mbpp_train.jsonl")]
    for i, m in enumerate(mb[:300]):
        tests = m["test_list"]
        items.append({"id": f"mbpp{i:04d}", "src": "mbpp", "cat": "mbpp", "lang": "en",
                      "prompt": m["text"] + "\nYour code should pass these tests:\n" + "\n".join(tests),
                      "tests": tests, "setup": m.get("test_setup_code", ""), "teacher": GLM})
    items.sort(key=lambda i: i["teacher"] == GEMINI)  # cheap coverage first, Gemini last
    return items


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="per-source limit (for samples)")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    items = load_items()
    if a.only: items = [i for i in items if i["src"] in a.only.split(",")]
    if a.limit:
        by = {}
        for i in items: by.setdefault(i["src"], []).append(i)
        items = [x for v in by.values() for x in v[: a.limit]]
    print(f"{len(items)} items, unshare sandbox: {UNSHARE}, credit ${credits_left():.2f}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(make, items))
    print(f"run done: {spent['n']} new, ${spent['usd']:.2f}")
