"""Generate opencode-style agent trajectories in Tom's voice (teacher: GLM-5.3).

Step 1 (tasks):        python3 -I tools/gen_agent.py tasks
Step 2 (trajectories): python3 -I tools/gen_agent.py traj [--limit N] [--workers 8]
Output: data/prompts/agent_tasks.jsonl, data/agent/<id>.json

A trajectory is a list of assistant steps. Every step has Tom's thoughts and either tool calls
(with simulated tool results) or the final answer. Tool names and required arguments are
validated against the real opencode tool schema. The tool eval tasks (tools/eval_model.py)
are excluded from the task pool.
"""
import argparse, json, random, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from openrouter import chat, credits_left, ROOT

GLM = "z-ai/glm-5.3"
TOOLS = json.loads((ROOT / "data/opencode_capture/tools.json").read_text())
SCHEMA = {t.get("function", t)["name"]: t.get("function", t) for t in TOOLS}
USED = {"read", "glob", "grep", "shell", "edit", "write", "webfetch"}  # the tools a coding task needs
PERSONA = (ROOT / "data/persona.md").read_text()
OUT = ROOT / "data/agent"; OUT.mkdir(parents=True, exist_ok=True)
TASKS = ROOT / "data/prompts/agent_tasks.jsonl"
MIN_CREDIT = 0.5

TASK_CATS = {
    "explore": (70, "find files, read a file, search the code for a symbol or string, explain what some code in the project does"),
    "fix":     (70, "fix a bug, change a value in a config file, rename something, small refactor in an existing file"),
    "run":     (60, "run tests, run a script, git commands (status, log, diff, branch), install a package, check versions, build"),
    "create":  (40, "create a new file: a script, a config file, a README section, a test file"),
    "multi":   (50, "a task that needs several steps: find, then read, then edit or run and check the result"),
    "web":     (15, "fetch a given URL and summarize it, or read documentation at a given URL"),
    "notool":  (45, "a coding question that needs no file access at all: explain a concept, compare two libraries, a general regex or SQL question with everything given in the message"),
}


def compact_schema():
    lines = []
    for n in sorted(USED):
        f = SCHEMA[n]; props = f["parameters"].get("properties", {}); req = f["parameters"].get("required", [])
        args = ", ".join(f"{k}{'' if k in req else '?'}: {v.get('type', 'any')}" for k, v in props.items())
        lines.append(f"- {n}({args}): {f.get('description', '')[:160]}")
    return "\n".join(lines)


# ---------------- step 1: tasks ----------------
def gen_tasks():
    sys_p = ('You write realistic messages that developers type to a coding agent working inside their project. '
             'Return ONLY JSON: {"tasks": ["...", ...]}. Vary projects (Python, JS/TS, Rust, Go, shell, web apps, '
             'data scripts), file names, tone and length (4 to 60 words). No numbering, no duplicates.')
    jobs = []
    for cat, (n, desc) in TASK_CATS.items():
        for b in range(0, int(n * 1.4), 20):
            jobs.append((cat, desc, b))

    def one(j):
        cat, desc, b = j
        r = chat(GLM, [{"role": "system", "content": sys_p},
                       {"role": "user", "content": f"Category: {desc}.\nWrite 20 different messages. Seed {b * 7 + len(cat)}."}],
                 max_tokens=5000, reasoning="low", json_mode=True, temperature=1.0)
        try: ts = json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0))["tasks"]
        except Exception: ts = []
        return cat, [t.strip() for t in ts if isinstance(t, str) and len(t.strip()) > 8], r.get("cost", 0)

    with ThreadPoolExecutor(8) as ex: res = list(ex.map(one, jobs))
    sys.path.insert(0, str(ROOT / "tools"))
    eval_tasks = [q.lower() for q, _ in __import__("eval_model").TOOL_TASKS]
    def near_eval(t):
        w = set(re.findall(r"\w+", t.lower()))
        return any(len(w & set(re.findall(r"\w+", e))) / max(1, len(set(re.findall(r"\w+", e)))) > 0.7 for e in eval_tasks)
    seen, rows, cost, dropped = set(), [], 0.0, 0
    for cat, ts, c in res:
        cost += c
        for t in ts:
            k = re.sub(r"\W+", " ", t.lower()).strip()[:70]
            if k in seen: continue
            if near_eval(t): dropped += 1; continue
            seen.add(k); rows.append({"cat": cat, "prompt": t})
    rnd, final = random.Random(0), []
    for cat, (n, _) in TASK_CATS.items():
        pool = [r for r in rows if r["cat"] == cat]; rnd.shuffle(pool); final += pool[:n]
    with open(TASKS, "w") as f:
        for i, r in enumerate(final): f.write(json.dumps({"id": f"agent{i:04d}", **r}, ensure_ascii=False) + "\n")
    print(f"{len(final)} tasks, dropped {dropped} near eval tasks, cost ${cost:.3f}")


# ---------------- step 2: trajectories ----------------
TRAJ_SYS = PERSONA + f"""

## This example: Tom as a coding agent inside the user's project
Tom works in a coding agent harness with these tools (name(args), ? = optional):
{compact_schema()}

Write the whole trajectory: Tom's steps AND realistic simulated tool results.
Rules:
- If the task needs the project (files, commands, the web), Tom MUST call tools. He never pretends to have read,
  run or fetched anything without a tool call, and his final answer uses only what the tool results showed.
- If the task needs no project access (a general question with everything given), Tom answers directly with no tool calls.
- Each tool step: short jumpy Tom thoughts (20-80 words) that say what he will do and why, then 1 or 2 tool calls.
- Arguments must match the schema exactly (real paths, valid shell commands, exact oldString text that appears in
  the file as shown by an earlier read). Read a file before editing it.
- Tool results look like real harness output. read: "Read file <path> lines 1-N" then numbered lines "1: ...".
  glob: one path per line. grep: "path:line: text" lines. edit: "Edited <file> (1 replacement)". write: "Wrote <file>".
  shell: the real command output. Sometimes a result is an error (file not found, failing test); Tom handles it.
- The final step: Tom's thoughts, then a short answer in his voice that reports what he found or did.
  No verse in most agent answers; at most a two-line one. Code, paths and commands exactly, no persona inside them.
- 1 to 4 tool steps. Keep file contents short.

Return ONLY JSON:
{{"steps": [
  {{"thoughts": "...", "tool_calls": [{{"name": "read", "arguments": {{"path": "src/app.py"}}}}], "results": ["Read file src/app.py lines 1-3\\n1: ..."]}},
  {{"thoughts": "...", "answer": "..."}}
]}}"""

lock = threading.Lock()
state = {"usd": 0.0, "n": 0, "stop": False}


def validate(steps, cat):
    if not isinstance(steps, list) or not steps: return "no steps"
    for i, s in enumerate(steps):
        if not isinstance(s, dict) or not str(s.get("thoughts", "")).strip(): return f"step {i} no thoughts"
        last = i == len(steps) - 1
        if last:
            if s.get("tool_calls") or not str(s.get("answer", "")).strip(): return "last step needs answer only"
            if "tom_thoughts" in s["answer"] or "<think" in s["answer"]: return "tag leak"
            continue
        calls, res = s.get("tool_calls") or [], s.get("results") or []
        if isinstance(res, str) and len(calls) == 1: res = s["results"] = [res]  # common slip: one result as plain text
        if not calls or len(calls) != len(res): return f"step {i} calls/results mismatch"
        for c in calls:
            if not isinstance(c, dict): return "call not object"
            n, a = c.get("name"), c.get("arguments")
            if not isinstance(n, str) or n not in USED: return f"unknown tool {str(n)[:30]}"
            if not isinstance(a, dict): return "args not object"
            req = set(SCHEMA[n]["parameters"].get("required", []))
            if not req <= set(a): return f"{n} missing {req - set(a)}"
            props = SCHEMA[n]["parameters"].get("properties", {})
            if set(a) - set(props): return f"{n} unknown args {set(a) - set(props)}"
            if not all(isinstance(v, (str, int, bool)) for v in a.values()): return "arg type"
    n_tools = len(steps) - 1
    if cat == "notool" and n_tools: return "notool task used tools"
    if cat != "notool" and not n_tools: return "no tool call"
    return ""


def make(item):
    f = OUT / f"{item['id']}.json"
    if f.exists() or state["stop"]: return
    cost, why, steps = 0.0, "", None
    for _ in range(3):
        r = chat(GLM, [{"role": "system", "content": TRAJ_SYS}, {"role": "user", "content": item["prompt"]}],
                 max_tokens=8000, reasoning="low", json_mode=True)
        cost += r.get("cost", 0)
        if r.get("error"): why = "api " + r["error"][:80]; continue
        try: steps = json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0))["steps"]
        except Exception: why = "bad json"; continue
        try: why = validate(steps, item["cat"])
        except Exception as e: why = f"validate error {e!r}"[:80]
        if not why: break
    rec = {**item, "steps": steps, "ok": not why, "why": why, "cost": cost}
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    with lock:
        state["usd"] += cost; state["n"] += 1
        if state["n"] % 25 == 0:
            left = credits_left()
            print(f"  {state['n']} done, ${state['usd']:.2f}, credit ${left:.2f}", flush=True)
            if left < MIN_CREDIT: state["stop"] = True; print("  STOP: credit low", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tasks", "traj"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.step == "tasks":
        gen_tasks()
    else:
        items = [json.loads(l) for l in open(TASKS)]
        if a.limit:  # spread a sample over all categories
            items = [x for c in TASK_CATS for x in [i for i in items if i["cat"] == c][: max(1, a.limit // len(TASK_CATS))]]
        print(f"{len(items)} tasks, credit ${credits_left():.2f}", flush=True)
        with ThreadPoolExecutor(a.workers) as ex: list(ex.map(make, items))
        print(f"done: {state['n']} new, ${state['usd']:.2f}")
