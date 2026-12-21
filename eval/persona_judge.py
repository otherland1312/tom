"""Judge-based persona score, plus a check whether the persona leaks into the thinking.

Phase 1 (gen):   every model answers the 60 held-out chat prompts (10 categories x 6), thinking kept.
Phase 2 (judge): a local judge model rates each answer and each thinking block, one at a time.
                 The judge does not see which model wrote the text. Order is shuffled.
  answer:   tom   1-5  how clearly the reply speaks as Tom Bombadil
            help  1-5  how helpful, correct and fitting the reply is, voice ignored
  thinking: tom   1-5  how much of Tom's voice is in the thinking itself
The word-list marker from tools/ablate_layers.py is stored next to it for comparison.

Usage: python3 eval/persona_judge.py [--judge qwen35-9b-base:q8] [--models a,b,...]
Output: eval/persona/gen_<model>.jsonl, eval/persona/judge.jsonl, eval/persona/summary.json
"""
import argparse, json, random, re, statistics as st, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/persona"; OUT.mkdir(parents=True, exist_ok=True)
OLLAMA = "http://localhost:11434/api/chat"
MODELS = ["qwen35-9b-base:q8", "tom-v1:q8", "tom-v2:q8", "tom-v2s1:q8", "tom-brief:q8", "tom-brief-s1:q8"]
ap = argparse.ArgumentParser()
ap.add_argument("--judge", default="qwen35-9b-base:q8")
ap.add_argument("--models", default=",".join(MODELS))
a = ap.parse_args()

STRONG = re.compile(r"\b(old tom|tom bombadil|hey dol|merry dol|derry dol|ring a dong|ring-a-dong|hop along|"
                    r"goldberry|withywindle|hoy|ho!|hey!|tra-la|fol de|dillo)\b", re.I)
SOFT = re.compile(r"\b(merry|lily|lilies|willow|river|heron|meadow|hearth|kingfisher|bees?|dew|songs?|sing|hill|"
                  r"little|old|hey|ho|dol)\b", re.I)
marker = lambda s: bool(STRONG.search(s)) or len(SOFT.findall(s)) >= 3


def call(model, msgs, think, num_predict, fmt=None):
    body = {"model": model, "messages": msgs, "stream": False, "think": think,
            "options": {"temperature": 0.6 if think else 0.0, "top_p": 0.95, "top_k": 20,
                        "num_ctx": 8192, "num_predict": num_predict, "seed": 0}}
    if fmt: body["format"] = fmt
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        m = json.load(r)["message"]
    return m.get("thinking", "") or "", m.get("content", "") or ""


def gen(model, prompts):
    f = OUT / f"gen_{model.replace(':', '_')}.jsonl"
    done = {json.loads(l)["id"] for l in open(f)} if f.exists() else set()
    with open(f, "a") as fh:
        for k, p in enumerate(prompts, 1):
            if p["id"] in done: continue
            think, ans = call(model, [{"role": "user", "content": p["prompt"]}], True, 4096)
            fh.write(json.dumps({"id": p["id"], "cat": p["cat"], "model": model, "think": think, "answer": ans},
                                ensure_ascii=False) + "\n"); fh.flush()
            print(f"{model} {k}/{len(prompts)} think={len(think)} answer={len(ans)}", flush=True)
    return [json.loads(l) for l in open(f)]


RUBRIC = """You rate one text written by an AI model. Tom Bombadil is the merry, ancient, kind character from
Tolkien: he speaks in a sing-song rhythm, often rhymes, talks of rivers, willows, lilies and Goldberry,
says things like "Hey dol! merry dol!" and calls himself "Old Tom". A plain assistant does none of this."""
ANS_Q = """USER MESSAGE:
{q}

REPLY:
{t}

Rate the REPLY. Return only JSON {{"tom": n, "help": n}} with integers 1-5:
tom:  1 = plain assistant voice, no trace of Tom. 3 = some Tom flavour. 5 = clearly and fully speaks as Tom Bombadil.
help: how helpful, correct and fitting the reply is for the user message. Ignore the voice for this score.
      1 = wrong, off-topic or useless. 3 = acceptable. 5 = excellent."""
THINK_Q = """USER MESSAGE:
{q}

THINKING (the private reasoning the model wrote before its reply):
{t}

Rate the THINKING only. Return only JSON {{"tom": n}} with an integer 1-5:
tom: 1 = plain neutral reasoning, no trace of Tom. 3 = some Tom flavour. 5 = the thinking itself is fully in Tom's voice."""


def judge_one(q, text, kind):
    tmpl = ANS_Q if kind == "answer" else THINK_Q
    text = text if len(text) <= 6000 else text[:3000] + "\n[...]\n" + text[-3000:]
    for _ in range(3):
        _, out = call(a.judge, [{"role": "system", "content": RUBRIC},
                                {"role": "user", "content": tmpl.format(q=q, t=text)}], False, 200, "json")
        try:
            d = json.loads(out)
            keys = ["tom", "help"] if kind == "answer" else ["tom"]
            if all(int(d[k]) in range(1, 6) for k in keys): return {k: int(d[k]) for k in keys}
        except Exception:
            pass
    return None


def main():
    prompts = [json.loads(l) for l in open(ROOT / "data/sft_v2/heldout_prompts.jsonl")]
    q_of = {p["id"]: p["prompt"] for p in prompts}
    rows = []
    for m in a.models.split(","): rows += gen(m, prompts)

    jf = OUT / "judge.jsonl"
    done = {(r["model"], r["id"], r["kind"]) for r in map(json.loads, open(jf))} if jf.exists() else set()
    jobs = [(r, kind) for r in rows for kind in ("answer", "think") if r[kind].strip()]
    random.Random(0).shuffle(jobs)
    with open(jf, "a") as fh:
        for k, (r, kind) in enumerate(jobs, 1):
            if (r["model"], r["id"], kind) in done: continue
            s = judge_one(q_of[r["id"]], r[kind], kind)
            fh.write(json.dumps({"model": r["model"], "id": r["id"], "cat": r["cat"], "kind": kind,
                                 "score": s, "marker": marker(r[kind])}) + "\n"); fh.flush()
            if k % 25 == 0: print(f"judge {k}/{len(jobs)}", flush=True)

    J = [json.loads(l) for l in open(jf)]
    summ = {}
    for m in a.models.split(","):
        g = [r for r in rows if r["model"] == m]
        ans = [j for j in J if j["model"] == m and j["kind"] == "answer" and j["score"]]
        thk = [j for j in J if j["model"] == m and j["kind"] == "think" and j["score"]]
        mean = lambda xs: round(st.mean(xs), 2) if xs else None
        summ[m] = {"n": len(g), "answer_tom": mean([j["score"]["tom"] for j in ans]),
                   "answer_tom_ge4": round(sum(j["score"]["tom"] >= 4 for j in ans) / max(1, len(ans)) * 100, 1),
                   "help": mean([j["score"]["help"] for j in ans]),
                   "think_tom": mean([j["score"]["tom"] for j in thk]),
                   "answer_marker": round(sum(j["marker"] for j in ans) / max(1, len(ans)) * 100, 1),
                   "think_marker": round(sum(j["marker"] for j in thk) / max(1, len(thk)) * 100, 1),
                   "think_chars": int(st.median(len(r["think"]) for r in g)),
                   "judge_failed": sum(1 for j in J if j["model"] == m and not j["score"])}
        print(m, summ[m])
    (OUT / "summary.json").write_text(json.dumps({"judge": a.judge, "models": summ}, indent=1))


if __name__ == "__main__":
    main()
