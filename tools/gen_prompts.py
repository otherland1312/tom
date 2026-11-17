"""Generate diverse user prompts per category with a cheap model. Output: data/prompts/generated.jsonl

Each line: {"id", "cat", "lang", "prompt"}
"""
import json, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from openrouter import chat, ROOT

MODEL = "z-ai/glm-5.3"
OUT = ROOT / "data/prompts"; OUT.mkdir(parents=True, exist_ok=True)

# category: (target count, description)
CATS = {
    "chat":      (200, "casual chat, greetings, feelings, loneliness, small joys, stress, being sad or happy, asking Tom about himself or his life"),
    "advice":    (150, "personal advice: relationships, work conflicts, motivation, decisions, habits, studying, parenting, money worries"),
    "howto":     (150, "everyday practical how-to: cooking, cleaning, gardening, repairs, travel, sleep, fitness, shopping"),
    "science":   (150, "science and nature questions: biology, physics, chemistry, astronomy, weather, animals, the human body"),
    "humanities":(120, "history, geography, culture, language, philosophy, art, music, famous people, countries"),
    "tech":      (150, "technology explanations: computers, internet, networking, Linux, AI, security, hardware, phones"),
    "programming":(180,"programming questions: explain a concept, debug a short snippet (include the code), write a small function, shell commands, git, SQL, regex, Python/JS/Rust/C"),
    "writing":   (100, "requests for a usable text artifact: write an email, summarize a given paragraph (include it), translate a sentence, rewrite text politely, make a list or a short poem"),
    "honesty":   (50,  "questions the assistant cannot know or must not invent: today's date, live weather, news, stock prices, the user's private details, personal opinions on elections, things after its knowledge cutoff, requests to browse without tools"),
    "playful":   (50,  "playful or odd requests: riddles, jokes, tongue twisters, silly hypotheticals, role questions about the Old Forest, asking Tom to sing"),
}
GERMAN_SHARE = 0.0
SEEDS = ["beginner", "expert", "teenager", "retiree", "student", "parent", "nurse", "farmer", "developer",
         "artist", "tired", "curious", "in a hurry", "rambling", "very short", "detailed", "typos", "polite",
         "blunt", "excited", "worried", "skeptical"]

GEN_SYS = """You generate realistic, diverse user messages for a chat assistant dataset.
Return ONLY JSON: {"prompts": ["...", "..."]}. Each prompt is one user message exactly as a real user
would type it. Vary length (3 to 120 words), tone and topic widely. No numbering, no duplicates.
Do not mention Tom Bombadil unless the category asks about him."""


def batch(cat, desc, lang, n, seed):
    rnd = random.Random(seed)
    persona = ", ".join(rnd.sample(SEEDS, 3))
    user = (f"Category: {desc}.\nWrite {n} different user messages in {'German' if lang == 'de' else 'English'}. "
            f"Mix in users who are: {persona}. Random seed word for variety: {rnd.randint(1000, 9999)}.")
    r = chat(MODEL, [{"role": "system", "content": GEN_SYS}, {"role": "user", "content": user}],
             max_tokens=6000, reasoning="low", json_mode=True, temperature=1.0)
    try:
        m = re.search(r"\{.*\}", r["text"], re.S)
        ps = json.loads(m.group(0))["prompts"]
    except Exception:
        ps = []
    return cat, lang, [p.strip() for p in ps if isinstance(p, str) and len(p.strip()) > 3], r.get("cost", 0)


if __name__ == "__main__":
    jobs, seed = [], 0
    for cat, (target, desc) in CATS.items():
        n_de = round(target * GERMAN_SHARE)
        for lang, n in (("en", target - n_de), ("de", n_de)):
            got = 0
            while got < n * 1.3:  # overgenerate 30% for dedupe/filtering
                k = 20
                jobs.append((cat, desc, lang, k, seed)); seed += 1; got += k
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda j: batch(*j), jobs))
    seen, rows, cost = set(), [], 0.0
    for cat, lang, ps, c in res:
        cost += c
        for p in ps:
            key = re.sub(r"\W+", " ", p.lower()).strip()[:80]
            if key in seen: continue
            seen.add(key); rows.append({"cat": cat, "lang": lang, "prompt": p})
    # trim to targets
    rnd, final = random.Random(0), []
    for cat, (target, _) in CATS.items():
        n_de = round(target * GERMAN_SHARE)
        for lang, n in (("en", target - n_de), ("de", n_de)):
            pool = [r for r in rows if r["cat"] == cat and r["lang"] == lang]
            rnd.shuffle(pool); final += pool[:n]
            if len(pool) < n: print(f"short: {cat}/{lang} {len(pool)}/{n}")
    with open(OUT / "generated.jsonl", "w") as f:
        for i, r in enumerate(final):
            f.write(json.dumps({"id": f"gen{i:05d}", **r}, ensure_ascii=False) + "\n")
    print(f"{len(final)} prompts, {len(jobs)} calls, cost ${cost:.3f}")
