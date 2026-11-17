"""Blind-judge pilot outputs: per prompt, all candidate responses shuffled as A/B/C/D, scored by a judge model.

Usage: python3 -I tools/pilot_judge.py [judge_model]
Writes data/pilot_judge.jsonl and data/pilot_report.html (blind view + reveal).
"""
import glob, html, json, os, random, re, sys, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for line in (ROOT / ".env").read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())
PILOT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/pilot"
JUDGE = sys.argv[2] if len(sys.argv) > 2 else "anthropic/claude-opus-5.5"
PERSONA = (ROOT / "data/persona.md").read_text()

by_prompt = defaultdict(list)
for f in glob.glob(str(PILOT / "*.json")):
    r = json.load(open(f)); by_prompt[r["id"]].append(r)

CRITERIA = ["voice", "verse", "thinking", "correct", "format"]
JUDGE_SYS = f"""You are a strict, fair judge of training data for a small model that should act as Tom Bombadil.
Here is the specification the writers were given:

{PERSONA}

You get one user message and several candidate responses (A, B, ...). Each response should contain a
<tom_thoughts> block (the character's thinking) followed by the reply. Score each candidate 1-10 on:
- voice: sounds like a merry, ancient, kind Bombadil; varied, not repetitive or generic
- verse: quality of the original rhymes and rhythm (scan, real rhymes, not forced); no quoting of the books
- thinking: jumpy and associative AND contains the real reasoning steps that lead to the answer
- correct: answer is correct, complete, honest, helpful; code/commands exact and clean, no persona inside code
- format: has the thought block, answer length fits the question
Return ONLY JSON: {{"A": {{"voice":n,"verse":n,"thinking":n,"correct":n,"format":n,"note":"<10 words"}}, ...}}"""


CACHE = PILOT.parent / (PILOT.name + "_judge_cache"); CACHE.mkdir(exist_ok=True)


def judge(pid):
    cf = CACHE / f"{pid}.json"
    if cf.exists():
        return json.loads(cf.read_text())
    rs = by_prompt[pid][:]
    random.Random(pid).shuffle(rs)
    letters = "ABCDEFGH"[: len(rs)]
    parts = [f"USER MESSAGE:\n{rs[0]['prompt']}\n"]
    for L, r in zip(letters, rs):
        parts.append(f"=== CANDIDATE {L} ===\n{r['text']}\n")
    body = {"model": JUDGE, "max_tokens": 4000, "reasoning": {"effort": "medium"},
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": "\n".join(parts)}],
            "usage": {"include": True}}
    cost, txt, finish, scores = 0.0, "", None, {}
    for attempt in range(6):
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
              headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json"})
        try:
            d = json.load(urllib.request.urlopen(req, timeout=600))
        except Exception as e:
            txt = f"HTTP error: {e}"; __import__("time").sleep(10 * (attempt + 1)); continue
        cost += d.get("usage", {}).get("cost", 0) or 0
        txt = d["choices"][0]["message"].get("content") or ""
        finish = d["choices"][0].get("native_finish_reason")
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            scores = json.loads(m.group(0)) if m else {}
            if scores: break
        except json.JSONDecodeError:
            scores = {}
    rec = {"id": pid, "order": [r["model"] for r in rs], "scores": scores, "finish": finish, "cost": cost,
           "raw": None if scores else txt[:2000]}
    if scores:
        cf.write_text(json.dumps(rec))
    return rec


with ThreadPoolExecutor(3) as ex:
    results = list(ex.map(judge, sorted(by_prompt)))
with open(PILOT.parent / (PILOT.name + "_judge.jsonl"), "w") as f:
    for r in results: f.write(json.dumps(r) + "\n")

agg = defaultdict(lambda: defaultdict(list))
for r in results:
    for L, model in zip("ABCDEFGH", r["order"]):
        s = r["scores"].get(L)
        if s:
            for c in CRITERIA: agg[model][c].append(s.get(c, 0))
    if not r["scores"]: print("NO SCORES", r["id"], r["finish"])
print(f"{'model':30} " + " ".join(f"{c:>8}" for c in CRITERIA) + "    mean")
for model, d in sorted(agg.items(), key=lambda kv: -sum(sum(v) / len(v) for v in kv[1].values())):
    means = [sum(d[c]) / len(d[c]) for c in CRITERIA]
    print(f"{model:30} " + " ".join(f"{m:8.2f}" for m in means) + f"  {sum(means)/len(means):6.2f}")
print("judge cost $", round(sum(r["cost"] or 0 for r in results), 3))

# blind HTML report: per prompt, candidates by letter; model names hidden behind <details>
rows = []
for r in results:
    recs = {x["model"]: x for x in by_prompt[r["id"]]}
    rows.append(f"<section><h2>{html.escape(r['id'])}</h2><p class=q>{html.escape(recs[r['order'][0]]['prompt'])}</p><div class=grid>")
    for L, model in zip("ABCDEFGH", r["order"]):
        t = recs[model]["text"]
        m = re.search(r"<tom_thoughts>(.*?)</tom_thoughts>(.*)", t, re.S)
        think, ans = (m.group(1).strip(), m.group(2).strip()) if m else ("(no thought block)", t)
        s = r["scores"].get(L, {})
        rows.append(f"<article><h3>{L}</h3><details class=th><summary>thoughts</summary><pre>{html.escape(think)}</pre></details>"
                    f"<pre>{html.escape(ans)}</pre><details class=rev><summary>reveal</summary>{html.escape(model)} — "
                    + ", ".join(f"{c} {s.get(c,'?')}" for c in CRITERIA) + f" — {html.escape(str(s.get('note','')))}</details></article>")
    rows.append("</div></section>")
(PILOT.parent / (PILOT.name + "_report.html")).write_text(f"""<!doctype html><meta charset=utf-8><title>Bombadil teacher pilot</title>
<style>body{{font:15px/1.5 system-ui;margin:16px;background:#fbfaf6;color:#222}}h2{{margin-top:2em}}.q{{font-weight:600}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}}article{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px}}
pre{{white-space:pre-wrap;font:14px/1.45 Georgia,serif}}.th pre{{color:#666;font-style:italic}}.rev{{color:#a33;font-size:13px}}
@media(prefers-color-scheme:dark){{body{{background:#1b1b18;color:#ddd}}article{{background:#262622;border-color:#444}}.th pre{{color:#aaa}}}}</style>
<h1>Bombadil teacher pilot (blind)</h1><p>Each prompt shows the candidates in shuffled order. Read first, then open "reveal".</p>{''.join(rows)}""")
print("report:", PILOT.parent / (PILOT.name + "_report.html"))
