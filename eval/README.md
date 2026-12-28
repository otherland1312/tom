# Tests and raw results

What each test asked and found is in the [experiment log](../EXPERIMENTS.md). This page explains the files.

| Path | What it is |
|---|---|
| `run_eval.py` | The benchmark: GSM8K, MMLU-Pro and HumanEval through Ollama |
| `persona_judge.py` | The judge that rates the voice |
| `results/` | One line per question, and a `.summary.json` per run |
| `persona/` | Replies to the 60 held-out prompts, and the scores of the judge |
| `interp/` | The network probes: layers switched off, voice in steps, weight analysis, re-checks |
| `interp/study-draft/` | Summary of the network study with all caveats |
| `plans/` | Plans with a decision rule, written before a run |

## Names in `results/`

| Name | Run |
|---|---|
| `qwen35-9b-base_q8_baseline` | Base model, thinking on |
| `..._baseline_rerun32000` | The questions it missed, again with 32,000 tokens |
| `..._nothink`, `..._briefprompt_full` | Base model with thinking off, and with the "think briefly" prompt |
| `..._briefprompt` | The same prompt, stopped by a restart of the computer. Kept for the record |
| `tom-v1_q8_v1`, `tom-v2_q8_v2`, `tom-v2s1_q8_s1` | Tom v1, Tom v2, and v2 with a second training seed |
| `tom-brief_q8_brief`, `tom-brief-s1_q8_s1` | Only layers 0 to 15 of the adapter, for both seeds |
| `tools_*`, `tom-brief_q8`, `tom-brief-s1_q8`, `tom-v2s1_q8` | The 20 tool tasks (`tools/eval_model.py`) |

The benchmark files are not in the repository. `tools/get_data.py` downloads them. HumanEval runs code that a model wrote, so use a computer or container where that is acceptable.
