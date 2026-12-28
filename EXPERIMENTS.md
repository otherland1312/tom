# Experiment log

Every test of this project is in this list, including those that failed, were invalid, or proved an earlier claim wrong. The newest is at the bottom. The word "planned" means that the question and the decision rule were written down before the run.

**How to read the numbers**

- Two setups are used. Do not compare numbers across them. **Q8** is the full benchmark in Ollama (`eval/run_eval.py`, 12,000 tokens). **4-bit** is the probe setup (`tools/ablate_layers.py`, 2,048 tokens).
- p values are exact McNemar tests on the same questions. They are not corrected for the number of tests in this list.
- "Voice" is the share of 60 replies with Tom words (30 in E3 and E5). It does not rate quality.
- Every question got one reply per model.

| # | Date | Question | Planned? | Result | Status |
|:-:|---|---|:-:|---|---|
| E1 | 2026-11-17 | Does Tom keep the base model's skills? | no | Maths and knowledge look better, code is worse (v2: 84% against 96%) | **corrected** by E6 and E10 |
| E2 | 2026-11-22 | Where are the weight changes? | no | Spread over all layers. Tom words can be read from layer 22 | valid, does not show function |
| E3 | 2026-11-23 | Which layers carry which behaviour? | no | Layers 0 to 15 are enough for short thinking. The voice needs layers 16 to 31 | valid, small samples |
| E4 | 2026-11-23 | Does E3 hold with 444 items? | no | Yes. Layers 0 to 15 alone also score higher on GSM8K than full Tom (93.5% against 86.5%) | valid |
| E5 | 2026-11-23 | Does it repeat with a second training seed? And as a real model (tom-brief)? | no | The split repeats. tom-brief: 97.3% and 96.7% on GSM8K, against 92.0% for full Tom in both seeds | valid, **meaning corrected** by E10 |
| E6 | 2026-11-24 | Did the base model only run out of tokens in E1? | no | On knowledge, yes: 70.7% becomes 84.0%, better than Tom. On GSM8K, mostly not: 83.3% becomes 86.0% | valid |
| E7 | 2026-11-28 | How strong is the voice for a judge? | no | Tom v2 4.12 of 5, base 1.00 | valid, the judge is the base model |
| E8 | 2026-11-28 | Is the voice one direction that can be added? | no | No answer. A bug kept the steering off in all base rows | **invalid** |
| E9 | 2026-12-27 | Which part of layers 16 to 31 carries the voice? | question only | The MLPs, but only with layers 0 to 15 on | valid, one seed (full strength repeated in E12) |
| E10 | 2026-12-27 | Is training needed for short thinking? | question only | No. The base model with thinking off scores about the same as tom-brief | valid |
| E11 | 2026-12-27 | Is a "think briefly" prompt enough? | question only | Yes. 96.7%, 83.3% and 98.0%. Better than Tom v2 on knowledge and code | valid, 61 of 350 items ran a day later |
| E12 | 2026-12-27 | Is there a voice strength that costs nothing? | question only | None found. Voice and loss grow together | valid, loss is uncertain per seed |
| E13 | 2026-12-28 | Can the voice come without training, at a loss of at most 2 points? | **yes** | No. All arms fail the rule. A short prompt gives as much voice as training, at about the same price in maths. Rewriting a finished answer costs nothing, but gives the voice in only 58% of replies | valid |

## Details

### E1 · Benchmarks of base, v1 and v2
Q8, 150 GSM8K, 150 MMLU-Pro, 50 HumanEval, 20 tool tasks. Results are in the README. Two faults were found later. The base model often ran out of tokens (E6), and Tom was trained on the GSM8K training split.
Files: `eval/results/*baseline*`, `*_v1.*`, `*_v2.*`, `tools_*`.

### E2 · Weight changes
`tools/analyze_weights.py` → `eval/interp/weights.json`. This view missed the effect of the early layers. E3 found it.

### E3, E4 · Layers switched off
4-bit. E3: 15 settings, 120 items each. E4: 4 settings, 444 items each. The layer blocks were chosen before the runs, the claims after them.
Files: `eval/interp/ablation.jsonl`, `ablation_big.jsonl`.

### E5 · Second training seed and tom-brief
The training was repeated with seed 1. `tools/mask_adapter.py` cuts the adapter to layers 0 to 15 (tom-brief). GSM8K: p = 0.021 and p = 0.039 against full Tom.
Files: `eval/interp/ablation_s1.jsonl`, `eval/results/tom-brief*`, `tom-v2s1*`.

### E6 · Base model with more room
The 69 questions that base missed in E1 ran again with 32,000 tokens. Only the misses ran again, so the base score can only go up.
File: `eval/results/qwen35-9b-base_q8_baseline_rerun32000.jsonl`.

### E7 · Voice judge
The judge does not see which model wrote a reply. Files: `eval/persona/`, script `eval/persona_judge.py`.

### E8 · Steering (invalid)
The log shows 4 to 15 calls of the steering code in the base rows, where thousands are needed. So these rows say nothing. In tom-brief the direction did run and gave no voice (0 to 2 of 16 replies). In full Tom, subtracting it twice at layer 28 gave 8 of 16 replies with the voice, against 16 of 16. It is 16 prompts per setting. The run was not repeated.
Files: `eval/interp/steering_sweep.txt`, `tools/steer.py`.

### E9 · Controls after a critical review
Three AI critics reviewed the project. They noted that the README placed the voice in the late MLPs with no direct test. The claim was withdrawn, then tested. 4-bit, 60 voice prompts, 200 GSM8K, 164 HumanEval.

| Fine-tune active in | Voice | GSM8K, checker | GSM8K, re-read | HumanEval |
|---|:-:|:-:|:-:|:-:|
| Layers 0–15 (from E4) | 5% | 93.5% | 94.0% | 85.4% |
| Layers 0–15 + attention of 16–31 | 5% | 92.5% | 93.5% | 79.9% |
| Layers 0–15 + MLPs of 16–31 | 72% | 81.5% | 85.5% | 76.8% |
| MLPs of 16–31 only | 25% | 79.0% | not re-read | 80.5% |
| MLPs of 0–15 only | 5% | 93.0% | not re-read | 81.7% |
| Everything, at 65% strength | 27% | 90.5% | 91.0% | 84.8% |
| Everything (from E4) | 83% | 86.5% | 87.5% | 79.9% |

The re-read corrects a fault of the checker. It takes the last number of the reply, and misses "thirty elves" or a verse that ends on another number. One AI rater re-read the wrong answers and knew the setting.
Files: `eval/interp/ablation_critic.jsonl`, `gsm8k_recheck.json`.

### E10, E11 · Free baselines
Q8, the questions of E1. The untrained base model with thinking off, and with the prompt "Think briefly. Keep your reasoning to a few short sentences, then give the answer."

| | GSM8K | MMLU-Pro | HumanEval |
|---|:-:|:-:|:-:|
| Base, thinking off | 96.7% | 81.3% | 88.0% |
| Base, "think briefly" prompt | 96.7% | 83.3% | 98.0% |
| tom-brief | 97.3% | 78.0% | 94.0% |
| Tom v2 | 92.0% | 75.3% | 84.0% |
| p, thinking off against tom-brief | 1.00 | 0.30 | 0.38 |
| p, prompt against tom-brief | 1.00 | 0.10 | 0.50 |
| p, prompt against Tom v2 | 0.07 | 0.02 | 0.04 |

The prompt does not make the thinking as short as training does: 3,484 characters on GSM8K and 9,703 on MMLU-Pro, against 446 and 1,731 for Tom v2. A computer restart on 2026-12-27 stopped the prompt run. The 11 failed MMLU-Pro items and all 50 HumanEval items ran on 2026-12-28 with `--fill`. The incomplete first file is kept.

So a free switch or a free prompt gives about the same scores as tom-brief. The gain of E5 over full Tom is real, but it is no reason to train a model for short thinking. This baseline should have been in E1.
Files: `eval/results/qwen35-9b-base_q8_nothink.*`, `qwen35-9b-base_q8_briefprompt*`.

### E12 · Voice dial
4-bit. Layers 0 to 15 stay on. The MLPs of layers 16 to 31 run at 0, 25, 50, 75 or 100% strength. Both training seeds, 60 voice prompts and 200 GSM8K questions each.

| Strength | Voice, seed 0 / 1 | GSM8K re-read, seed 0 / 1 | Mean change in points (95% interval) |
|:-:|:-:|:-:|:-:|
| 0% | 5% / 5% | 94.0% / 91.5% | |
| 25% | 8% / 2% | 92.5% / 93.0% | 0.0 (−2.8 to +2.8) |
| 50% | 23% / 25% | 91.5% / 90.5% | −1.8 (−5.0 to +1.3) |
| 75% | 60% / 58% | 90.5% / 86.5% | −4.3 (−8.3 to −0.8) |
| 100% | 72% / 78% | 85.5% / 89.5% | −5.3 (−9.0 to −1.8) |

The voice curve repeats. The loss is clear in seed 0 (p = 0.0009 at 100%), but not in seed 1 alone (p = 0.50). The re-read covered all 193 replies the checker marked wrong in the new runs and accepted 44. The setting was hidden, except for seed 0 at 0% and 100%, which come from E9.
Files: `eval/interp/ablation_dial.jsonl`, `ablation_dial_s1.jsonl`, `dial_recheck.json`.

### E13 · Voice without training
Plan with the decision rule: [`eval/plans/2026-12-28-voice-without-training.md`](eval/plans/2026-12-28-voice-without-training.md). Scripts: `tools/voice_methods.py`, `tools/analyze_voice_methods.py`. The run stopped once, because the GPU ran out of memory. The plan lists the change.

4-bit, the same questions for every arm. 60 voice prompts, 1,000 GSM8K, 500 MMLU-Pro, 164 HumanEval. The reference is the base model with thinking off.

| Arm | Voice, word list | Voice, judge | GSM8K, checker | GSM8K, re-read | MMLU-Pro | HumanEval | Verdict |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Base, no voice | 3.3% | 0% | 93.9% | 94.1% | 76.2% | 86.6% | reference |
| Short prompt | 91.7% | 83% | 84.7% | 85.1% | 73.4% | 83.5% | **fail**, maths |
| Full voice rules as prompt | 73.3% | 85% | 32.9% | 38.1% | 58.8% | 80.5% | **fail**, voice and all skills |
| Solve first, then rewrite | 58.3% | 57% | 88.7% | 94.1% | 78.4% | 86.6% | **fail**, voice |
| Tom v2 (trained) | 86.7% | 77% | 83.1% | 86.6% | 68.6% | 76.8% | **fail**, all skills |

Loss against the reference in points, with 95% interval and p:

| Arm | GSM8K | MMLU-Pro | HumanEval |
|---|:-:|:-:|:-:|
| Short prompt | 9.0 (6.9 to 11.1), p < 0.0001 | 2.8 (−0.6 to 6.2), p = 0.12 | 3.0 (−2.4 to 8.5), p = 0.38 |
| Full voice rules | 56.0 (52.8 to 59.1), p < 0.0001 | 17.4 (13.2 to 21.6), p < 0.0001 | 6.1 (0.6 to 11.6), p = 0.04 |
| Solve, then rewrite | 0.0 (−0.4 to 0.4), p = 1.00 | −2.2 (−3.8 to −0.6), p = 0.01 | 0.0 (no change in any task), p = 1.00 |
| Tom v2 | 7.5 (5.6 to 9.4), p < 0.0001 | 7.6 (3.6 to 11.4), p = 0.0002 | 9.8 (3.0 to 17.1), p = 0.01 |

- **The short prompt against Tom v2.** Tom is 1.5 points better on GSM8K (p = 0.28) and 4.8 points worse on MMLU-Pro (p = 0.02). So three sentences do about what the training did, except for the short thinking.
- **The re-read.** The checker marked 1,167 replies wrong. An AI rater read the 323 that contain the right number, with the arm hidden, and accepted 147: 54 for the rewrite, 52 for the full rules, 35 for Tom, 4 for the short prompt, 2 for the reference. No verdict depends on it.
- **The gain of the rewrite on MMLU-Pro** is no better knowledge. The reference hit the token limit in 13% of these replies. All 14 questions that the rewrite won are among them: it picked an answer where the first reply was cut off.
- **The two voice scores do not agree for the full rules** (73% and 85%). The word list misses a voice without the typical words. This arm fails on the skills either way.

Looked at after the results, so not part of the plan: about half of the rewritten task replies have the voice (49% on GSM8K). In these 493 replies the model was right 460 times, and 461 times before the rewrite. So the zero loss is not only due to replies without a voice. The rewrite used the full rules as its prompt. The short prompt gave more voice. A rewrite with the short prompt was not tested.

Files: `eval/interp/voice_methods.jsonl`, `voice_methods_summary.json`, `voice_methods_recheck.json`, `eval/persona/gen_4bit-*`.

## Commands

```bash
uv run python tools/ablate_layers.py                                                        # E3
uv run python tools/ablate_layers.py --configs base,full,only_L0-15,only_mlp --n-persona 60 --n-gsm 200 --n-he 164 --tag big                              # E4
uv run python tools/rerun_failures.py qwen35-9b-base:q8 eval/results/qwen35-9b-base_q8_baseline.jsonl                                                    # E6
python3 eval/persona_judge.py                                                               # E7
uv run python tools/ablate_layers.py --configs mlp_L16-31,mlp_L0-15,L0-15+mlp_L16-31,L0-15+attn_L16-31,full_x0.65 --n-persona 60 --n-gsm 200 --n-he 164 --tag critic   # E9
uv run python eval/run_eval.py qwen35-9b-base:q8 --no-think --tag nothink                   # E10
uv run python eval/run_eval.py qwen35-9b-base:q8 --system "Think briefly. Keep your reasoning to a few short sentences, then give the answer." --tag briefprompt   # E11
uv run python tools/ablate_layers.py --configs dial_0.25,dial_0.5,dial_0.75 --n-persona 60 --n-gsm 200 --n-he 0 --tag dial                               # E12, seed 0
uv run python tools/ablate_layers.py --adapter runs/tom-v2s1/adapter --configs only_L0-15,L0-15+mlp_L16-31,dial_0.5,dial_0.25,dial_0.75 --n-persona 60 --n-gsm 200 --n-he 0 --tag dial_s1   # E12, seed 1
uv run python tools/voice_methods.py && python3 tools/analyze_voice_methods.py              # E13
```
