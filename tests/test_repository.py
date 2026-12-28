"""The published numbers come from the raw results, the data can be read, and the links work."""
import json
import re
import subprocess
import unittest
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval/results"
BENCHES = ("gsm8k", "mmlu_pro", "humaneval")
RUNS = {      # row in the README -> result file
    "Base, thinking on": "qwen35-9b-base_q8_baseline",
    "Base, thinking off": "qwen35-9b-base_q8_nothink",
    'Base, "think briefly" prompt': "qwen35-9b-base_q8_briefprompt_full",
    "Tom v1": "tom-v1_q8_v1",
    "Tom v2": "tom-v2_q8_v2",
    "tom-brief": "tom-brief_q8_brief",
}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tracked(pattern):
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", pattern], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / f for f in out.splitlines() if (ROOT / f).exists()]


def correct(run, bench):
    return [r["ok"] for r in rows(RESULTS / f"{run}.jsonl") if r["bench"] == bench]


def accuracy(run, bench):
    ok = correct(run, bench)
    return round(100 * sum(ok) / len(ok), 1)


def mcnemar(a, b):
    x, y = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b))
    return min(1, 2 * sum(comb(x + y, k) for k in range(min(x, y) + 1)) / 2 ** (x + y))


class Numbers(unittest.TestCase):
    def test_summaries_agree_with_the_raw_results(self):
        files = tracked("eval/results/*.summary.json")
        self.assertTrue(files)
        for f in files:
            s = json.loads(f.read_text())
            for b in BENCHES:
                with self.subTest(file=f.name, bench=b):
                    self.assertEqual(s[b]["acc"], accuracy(f.name.removesuffix(".summary.json"), b))

    def test_readme_table_agrees_with_the_raw_results(self):
        table = {}
        for line in (ROOT / "README.md").read_text().splitlines():
            cells = [c.strip().replace("*", "") for c in line.split("|")]
            if len(cells) == 7 and cells[1] in RUNS:      # the table with four columns of numbers
                table[cells[1]] = [float(c.rstrip("%")) for c in cells[2:5]]
        self.assertEqual(set(table), set(RUNS))
        for name, run in RUNS.items():
            with self.subTest(row=name):
                self.assertEqual(table[name], [accuracy(run, b) for b in BENCHES])

    def test_voice_table_agrees_with_the_scores_of_the_judge(self):
        models = json.loads((ROOT / "eval/persona/summary.json").read_text())["models"]
        names = {"Base": "qwen35-9b-base:q8", "Tom v1": "tom-v1:q8", "Tom v2": "tom-v2:q8",
                 "Tom v2, second training run": "tom-v2s1:q8", "tom-brief": "tom-brief:q8"}
        found = 0
        for line in (ROOT / "README.md").read_text().splitlines():
            cells = [c.strip().replace("*", "") for c in line.split("|")]
            if len(cells) == 6 and cells[1] in names:
                found += 1
                m = models[names[cells[1]]]
                with self.subTest(row=cells[1]):
                    self.assertEqual([float(c.rstrip("%")) for c in cells[2:5]], [m["answer_tom"], round(m["answer_tom_ge4"]), m["think_tom"]])
        self.assertEqual(found, len(names))

    def test_table_of_voice_methods_agrees_with_the_raw_results(self):
        accepted = json.loads((ROOT / "eval/interp/voice_methods_recheck.json").read_text())["accepted"]
        score = {}
        for r in rows(ROOT / "eval/interp/voice_methods.jsonl"):
            ok = r["ok"] or (r["bench"] == "gsm8k" and r["i"] in accepted.get(r["arm"], []))
            score.setdefault((r["arm"], r["bench"]), []).append(ok)
        self.assertEqual(sum(map(len, score.values())), 8620)
        names = {"No voice, thinking off": "plain", "Prompt of three sentences": "prompt_short", "Prompt with the full voice rules": "prompt_full",
                 "Solve first, then rewrite as Tom": "restyle", "Training (Tom v2)": "tom_v2"}
        text = (ROOT / "README.md").read_text()
        for name, arm in names.items():
            with self.subTest(row=name):
                cells = re.search(rf"(?m)^\| {re.escape(name)} \| (.*)", text)[1].split("|")
                want = [round(100 * sum(score[arm, b]) / len(score[arm, b]), 1) for b in ("persona", *BENCHES)]
                self.assertEqual([float(c.strip().rstrip("%")) for c in cells[:4]], want)

    def test_p_values_in_the_text(self):
        base, tom = RUNS["Base, thinking off"], RUNS["Tom v2"]
        brief, prompt = RUNS["tom-brief"], RUNS['Base, "think briefly" prompt']
        for a, b, bench, p in ((base, tom, "gsm8k", 0.039), (prompt, tom, "mmlu_pro", 0.02),
                               (prompt, tom, "humaneval", 0.04), (brief, tom, "gsm8k", 0.021)):
            with self.subTest(a=a, b=b, bench=bench):
                self.assertAlmostEqual(mcnemar(correct(a, bench), correct(b, bench)), p, delta=0.005)


class Files(unittest.TestCase):
    def test_json_can_be_read(self):
        for f in tracked("*.jsonl"):
            with self.subTest(file=str(f.relative_to(ROOT))):
                self.assertTrue(rows(f))
        for f in tracked("*.json"):
            with self.subTest(file=str(f.relative_to(ROOT))):
                json.loads(f.read_text())

    def test_training_data(self):
        for name, train, val in (("sft", 1913, 58), ("sft_v2", 2549, 81)):
            t, v = (rows(ROOT / "data" / name / f"{part}.jsonl") for part in ("train", "val"))
            self.assertEqual((len(t), len(v)), (train, val))
            self.assertFalse({r["id"] for r in t} & {r["id"] for r in v})
            for r in t + v:
                self.assertEqual(r["messages"][-1]["role"], "assistant", r["id"])
                self.assertTrue(r["messages"][-1].get("reasoning_content"), r["id"])

    def test_held_out_prompts_are_not_in_the_training_data(self):
        for name in ("sft", "sft_v2"):
            used = {m["content"] for r in rows(ROOT / "data" / name / "train.jsonl") for m in r["messages"] if m["role"] == "user"}
            for r in rows(ROOT / "data" / name / "heldout_prompts.jsonl"):
                self.assertNotIn(r["prompt"], used)

    def test_links(self):
        """Files that a page links to exist, and so do headings and the files named in the experiment log."""
        for page in tracked("*.md") + tracked("docs/*.html"):
            text = page.read_text()
            links = re.findall(r'\]\(([^)\s]+)\)', text) if page.suffix == ".md" else []
            for link in links + re.findall(r'(?:src|href)="([^"]+)"', text):
                if re.match(r"https?:|mailto:|data:|\.\./\.\./(releases|actions)", link):
                    continue
                target, _, anchor = link.partition("#")
                f = (page.parent / target) if target else page
                with self.subTest(page=page.name, link=link):
                    self.assertTrue(f.exists())
                    if anchor and f.suffix == ".md":
                        heads = [re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"(?m)^#+ (.*)", f.read_text())]
                        self.assertIn(anchor, heads)
        for name in re.findall(r"`((?:eval|tools|data)/[\w./-]+\.\w+)`", (ROOT / "EXPERIMENTS.md").read_text()):
            with self.subTest(log=name):
                self.assertTrue((ROOT / name).exists())


if __name__ == "__main__":
    unittest.main()
