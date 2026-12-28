# Plan: Tom's voice without training

Written 2026-12-28, before the main run. A smoke test with 4 items per benchmark ran first, to check that the code works. Its replies were read. No prompt, limit or rule was changed after it. The git commit of this plan is later than the start of the run. So the date is our own statement, not a public pre-registration. The run log stores the SHA-256 checksum of this file and of the two scripts at the start.

## Question

Training gives Tom his voice, but it costs about 5 points on GSM8K. Can the base model get the voice from a prompt or from a second rewriting step, and lose less?

## Arms

| Arm | Model | Thinking | What it gets |
|---|---|---|---|
| `plain` | base | off | the question only. This is the reference |
| `prompt_short` | base | off | a three-sentence Tom system prompt |
| `prompt_full` | base | off | the voice rules of `data/persona.md` as system prompt |
| `restyle` | base | off | the `plain` reply goes back to the model, which retells it as Tom |
| `tom_v2` | trained adapter | on (short) | the question only |

The exact prompts are in `tools/voice_methods.py`. All arms use the 4-bit model, temperature 0.6 and one reply per question.

## Items

- **Voice:** the 60 held-out chat prompts.
- **Maths:** GSM8K test, items 1 to 1,000. The first 200 are the items of the voice dial.
- **Knowledge:** 500 MMLU-Pro questions, seed 0.
- **Code:** all 164 HumanEval tasks.

## Decision rule

Loss is the score of `plain` minus the score of the arm, on the same questions.

- **Pass:** at least 80% of replies have the voice, the upper end of the 95% interval for the GSM8K loss is at most 2 points, and the measured loss on MMLU-Pro and HumanEval is at most 2 points each.
- **Fail:** the voice is below 80%, or the whole interval for the GSM8K loss is above 2 points, or MMLU-Pro or HumanEval shows a clear loss (exact McNemar test, p < 0.05).
- **Unclear:** everything else.

`tools/analyze_voice_methods.py` applies the rule. It was written before the main run.

## Scoring

- **Voice:** the word list of `tools/ablate_layers.py`. As a second view, the local judge of `eval/persona_judge.py` rates every reply from 1 to 5. The judge does not change the verdict.
- **GSM8K:** the checker takes the last number of the reply. It misses numbers written as words. So an AI rater re-reads the replies that the checker marked wrong and that contain the right number in digits or words. The arm is hidden. A reply counts only if it states the right number as its final answer. We report the scores before and after.
- Replies that hit the token limit are scored as they are.

## Known limits, known now

- The word list can be easy for a prompted model, because the prompt itself names the voice.
- MMLU-Pro and HumanEval are too small to confirm a 2-point limit. They can only show larger losses.
- One reply per question, one base model, two prompts. A better prompt can exist.
- `plain` has thinking off. The arms with thinking on and a Tom prompt are not tested.
- Three arms are tested against the rule with no correction for that.

## Second run: missing items of an earlier control

The control "base model, told to think briefly" lost 11 MMLU-Pro and 50 HumanEval items when the computer restarted on 2026-12-27. `eval/run_eval.py --fill` runs only these items. The other rows stay as they are.

## Changes after the start

- **2026-12-28, 13:10.** The run stopped at 12:21 in the `restyle` arm, because the GPU ran out of memory. 180 voice replies (`plain`, `prompt_short`, `prompt_full`) were finished and stay. `tools/voice_methods.py` now halves a batch that does not fit and tries again. Prompts, limits, sampling settings, scoring and the decision rule are the same. The voice scores of the three finished arms were known at this point. No maths, knowledge or code result was known.
