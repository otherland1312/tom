"""Convert data/gen/*.json into SFT samples for Qwen3.5's chat template.

Output: data/sft/train.jsonl, data/sft/val.jsonl, data/sft/heldout_prompts.jsonl
Each line: {"id", "src", "messages": [...]} where the LAST assistant message carries
"reasoning_content" (Tom's thoughts) and is the only one trained on.

Qwen3.5's template drops reasoning from earlier turns, so a k-turn conversation becomes
k samples: history (answers only) + the k-th turn with thoughts. That matches inference.
System prompts are mixed so the persona holds everywhere: none / short generic / opencode.
"""
import json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/sft"; OUT.mkdir(parents=True, exist_ok=True)
OC_SYS = (ROOT / "data/opencode_capture/system_prompt_public.txt").read_text()
GENERIC = [
    "You are a helpful assistant.",
    "You are a helpful, honest assistant.",
    "You are an AI assistant. Answer the user's questions.",
    "You are a knowledgeable assistant. Be accurate.",
    "Answer concisely and correctly.",
    "You are a friendly chatbot.",
]
import sys
V2 = "--v2" in sys.argv  # v2: + agent trajectories (with tools) + careful-thinking examples -> data/sft_v2
if V2: OUT = ROOT / "data/sft_v2"; OUT.mkdir(parents=True, exist_ok=True)
P_NONE, P_GENERIC = (0.50, 0.40) if V2 else (0.45, 0.40)  # rest: opencode system prompt
HELDOUT_AGENT = 10
HELDOUT_PER_CAT = 6             # gen prompts kept out of training for the persona eval
VAL_FRAC = 0.03


def system_for(rnd):
    x = rnd.random()
    if x < P_NONE: return None
    if x < P_NONE + P_GENERIC: return rnd.choice(GENERIC)
    return OC_SYS


def main():
    rnd = random.Random(7)
    recs = sorted((json.loads(f.read_text()) for f in (ROOT / "data/gen").glob("*.json")), key=lambda r: r["id"])
    recs = [r for r in recs if r["ok"] and r["turns"]]

    # hold out a few single-turn gen prompts per category (persona eval later)
    by_cat = {}
    for r in recs:
        if r["src"] == "gen": by_cat.setdefault(r["cat"], []).append(r)
    held = set()
    for cat, rs in by_cat.items():
        for r in rnd.sample(rs, min(HELDOUT_PER_CAT, len(rs))): held.add(r["id"])

    if V2:
        recs += sorted((json.loads(f.read_text()) for f in (ROOT / "data/careful").glob("*.json")), key=lambda r: r["id"])
        recs = [r for r in recs if r["ok"] and r["turns"]]
    samples = []
    for r in recs:
        if r["id"] in held: continue
        sys_p = system_for(rnd)
        for k, t in enumerate(r["turns"]):
            msgs = [{"role": "system", "content": sys_p}] if sys_p else []
            for h in r["turns"][:k]:
                msgs += [{"role": "user", "content": h["user"]}, {"role": "assistant", "content": h["answer"]}]
            msgs += [{"role": "user", "content": t["user"]},
                     {"role": "assistant", "content": t["answer"], "reasoning_content": t["thoughts"]}]
            samples.append({"id": f"{r['id']}_t{k}", "src": r["src"] + ("_careful" if r.get("careful") else ""),
                            "conv": r["id"], "tools": V2 and sys_p == OC_SYS, "messages": msgs})

    agent_held = []
    if V2:
        ag = sorted((json.loads(f.read_text()) for f in (ROOT / "data/agent").glob("*.json")), key=lambda r: r["id"])
        ag = [r for r in ag if r["ok"]]
        agent_held = rnd.sample(ag, HELDOUT_AGENT); hid = {r["id"] for r in agent_held}
        for r in ag:
            if r["id"] in hid: continue
            msgs = [{"role": "system", "content": OC_SYS}, {"role": "user", "content": r["prompt"]}]
            for st in r["steps"]:
                if st.get("tool_calls"):
                    msgs.append({"role": "assistant", "content": "", "reasoning_content": st["thoughts"],
                                 "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                                for c in st["tool_calls"]]})
                    msgs += [{"role": "tool", "content": str(res)} for res in st["results"]]
                else:
                    msgs.append({"role": "assistant", "content": st["answer"], "reasoning_content": st["thoughts"]})
            samples.append({"id": r["id"], "src": "agent_" + r["cat"], "conv": r["id"], "tools": True, "messages": msgs})

    # split by conversation so turns of one chat never land in both sets
    convs = sorted({s["conv"] for s in samples}); rnd.shuffle(convs)
    val_c = set(convs[: max(20, int(len(convs) * VAL_FRAC))])
    train = [s for s in samples if s["conv"] not in val_c]
    val = [s for s in samples if s["conv"] in val_c]
    rnd.shuffle(train)
    for name, rows in (("train", train), ("val", val)):
        with open(OUT / f"{name}.jsonl", "w") as f:
            for s in rows: f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(OUT / "heldout_prompts.jsonl", "w") as f:
        for r in recs:
            if r["id"] in held:
                f.write(json.dumps({"id": r["id"], "cat": r["cat"], "prompt": r["turns"][0]["user"]}, ensure_ascii=False) + "\n")

    if V2:
        with open(OUT / "heldout_agent.jsonl", "w") as f:
            for r in agent_held: f.write(json.dumps({"id": r["id"], "cat": r["cat"], "prompt": r["prompt"]}, ensure_ascii=False) + "\n")
    from collections import Counter
    sysc = Counter("none" if s["messages"][0]["role"] != "system" else
                   ("opencode" if s["messages"][0]["content"] == OC_SYS else "generic") for s in train)
    print(f"train {len(train)}  val {len(val)}  heldout {len(held)}")
    print("by src:", dict(Counter(s["src"] for s in train)))
    print("system prompts:", dict(sysc), " with tools:", sum(bool(s.get("tools")) for s in train))


if __name__ == "__main__":
    main()
