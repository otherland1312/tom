"""The scoring code that decides if an answer is right. A fault here would change every result."""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "tools")]
import eval_model  # noqa: E402
import run_eval  # noqa: E402


def reply(text):
    return mock.patch.object(run_eval, "chat", return_value=("thinking", text))


class Numbers(unittest.TestCase):
    def test_answer_line_wins(self):
        self.assertEqual(run_eval.last_number("Answer: 1,250\nThat took 3 steps."), 1250)

    def test_last_number_without_answer_line(self):
        self.assertEqual(run_eval.last_number("First 4, then 12."), 12)
        self.assertEqual(eval_model.last_num("It costs $1,250.50."), 1250.5)

    def test_no_number(self):
        self.assertIsNone(run_eval.last_number("Hey dol!"))
        self.assertIsNone(eval_model.last_num("Hey dol!"))


class Tasks(unittest.TestCase):
    def test_gsm8k(self):
        row = {"question": "?", "answer": "steps\n#### 1,200"}
        with reply("Answer: 1200"):
            self.assertTrue(run_eval.task_gsm("m", row, None)["ok"])
        with reply("Answer: 1201"):
            self.assertFalse(run_eval.task_gsm("m", row, None)["ok"])

    def test_mmlu_pro(self):
        row = {"question": "?", "options": ["a", "b", "c"], "answer": "B", "category": "x"}
        with reply("Answer: **B**"):
            self.assertTrue(run_eval.task_mmlu("m", row, None)["ok"])
        with reply("I do not know."):
            self.assertFalse(run_eval.task_mmlu("m", row, None)["ok"])

    def test_humaneval_runs_the_code(self):
        row = {"task_id": "t", "entry_point": "add", "prompt": "def add(a, b):\n",
               "test": "def check(f):\n    assert f(2, 3) == 5\n"}
        with reply("```python\ndef add(a, b):\n    return a + b\n```"):
            self.assertTrue(run_eval.task_he("m", row, None)["ok"])
        with reply("```python\ndef add(a, b):\n    return a - b\n```"):
            self.assertFalse(run_eval.task_he("m", row, None)["ok"])

    def test_tool_call_needs_the_right_tool_and_its_arguments(self):
        item = {"q": "Read a file", "want": ["read"]}
        need = {k: "x" for k in eval_model.REQ["read"]}
        self.assertTrue(need)
        for name, args, ok in (("read", need, True), ("read", {}, False), ("write", need, False)):
            with mock.patch.object(eval_model, "ollama", return_value=("", "", [{"function": {"name": name, "arguments": args}}])):
                self.assertEqual(eval_model.tool_run("m", item)["ok"], ok)
        with mock.patch.object(eval_model, "ollama", return_value=("I read it.", "", [])):
            self.assertFalse(eval_model.tool_run("m", item)["ok"])


if __name__ == "__main__":
    unittest.main()
