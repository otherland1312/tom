# T01 · One adapter, two behaviours, separable by depth

**A LoRA fine-tune taught Qwen3.5-9B two behaviours: short thinking and a persona. Do the two behaviours sit in different layers?**

![status: exploratory](https://img.shields.io/badge/status-exploratory-lightgrey)
![evidence: moderate, one model](https://img.shields.io/badge/evidence-moderate%2C%20one%20model-yellow)
![seed check: 2 seeds](https://img.shields.io/badge/seed%20check-2%20seeds-blue)

> [!NOTE]
> This study did not go through the Research Factory pipeline. It comes from an interactive Claude session in the tom project. There is no written plan from before the results and no second re-check script. AI critics reviewed the project on 2026-12-27, and their missing controls were then run. The full list of tests is in [`EXPERIMENTS.md`](../../../EXPERIMENTS.md). All claims below were formed after the results were visible.

## In short

- **Model.** Qwen3.5-9B with the tom v2 LoRA (rank 16, alpha 32). The LoRA covers attention in the 8 full-attention layers and the MLPs in all 32 layers, 128 modules in total. The training data teaches short, decisive thinking and the voice of Tom Bombadil.
- **Method.** We switch the LoRA off per block of layers at inference and measure persona, thinking length, GSM8K, HumanEval and tool calls. We also read the weight changes directly: size per module and a vocabulary projection of the main output directions.
- **Layers 0 to 15 are sufficient for short thinking.** With the LoRA only there, GSM8K thinking falls from 5,045 to 423 characters. The model keeps its normal voice (persona 5%). They are not necessary: thinking stays short without layers 0 to 7 (531 characters) or without 8 to 15 (554).
- **The persona needs layers 16 to 31.** Without them it is gone. MLP-only (all 32 layers) LoRA gives 80% persona, attention-only LoRA 3%. The late layers alone give only 30% persona. They depend on the changes in the early layers. The direct test shows the same: layers 0 to 15 plus the late MLPs give 72%, plus the late attention 5%, and the late MLPs alone 25%.
- **Meaning.** The adapter can be cut by depth. The early part alone (tom-brief) is more accurate than the full adapter on GSM8K in two training seeds: 97.3% against 92.0% and 96.7% against 92.0%. HumanEval goes the same way in both seeds. MMLU-Pro shows no reliable difference. The voice explains at least part of it. With layers 0 to 15 on, the late MLPs lower GSM8K by 5.3 points at full strength (95% interval 1.8 to 9.0, two seeds).
- **No practical gain from tom-brief.** The untrained base model with thinking off scores 96.7% on GSM8K, 81.3% on MMLU-Pro and 88.0% on HumanEval. No difference to tom-brief is significant.

- **The voice without training.** A later test with a written rule (E13 in the experiment log) compared prompts, a rewriting step and the trained adapter. A prompt of three sentences gives as much voice as the adapter and loses about as much maths. A rewrite of a finished answer loses nothing, but only 58% of replies have the voice.

## The claims and their tests

| # | Claim | Result | Verdict | Main caveat |
|:-:|---|---|:-:|---|
| 1 | LoRA in layers 0 to 15 alone gives short thinking without the persona | GSM8K thinking 423 characters (full adapter 421, base 5,045). Persona 5% (full 83%). 444 items. Seed 1: 423 characters, persona 3% | **supported, 2 seeds** | One model, one training set |
| 2 | The persona needs the late layers, and MLP changes carry it better than attention changes | Only MLP: 80% (seed 1: 83%). Only attention: 3% (seed 1: 3%). 30 to 60 chat prompts | **partly supported** | The late MLPs alone give 25%, with layers 0 to 15 72% (one seed for the first number, two for the second: 72% and 78%). The attention changes are about 4 times smaller than the MLP changes. Which late block carries most of the persona changes with the seed (without layers 24 to 31: 20% in seed 0, 3% in seed 1). The attention LoRA covers 8 layers, the MLP LoRA 32 |
| 3 | The late layers do not work alone | Only layers 16 to 31: persona 30% (seed 1: 47%), thinking 1,516 characters (seed 1: 1,826), 12.5% cut at the token limit (seed 1: 17.5%) | **supported, small sample** | 30 chat prompts and 40 GSM8K items only |
| 4 | Brevity alone is more accurate than the full adapter | GSM8K, 150 items, 12k tokens: seed 0 97.3% against 92.0% (p = 0.021), seed 1 96.7% against 92.0% (p = 0.039). Probe, 200 items: 93.5% against 86.5% (p = 0.009) | **supported on GSM8K** | HumanEval +10 and +8 points, not significant (50 tasks). MMLU-Pro: +2.7 and 0.0 points |
| 5 | The vocabulary projection of the weight changes shows where each behaviour sits | Tom words appear from layer 22. Layers 0 to 15 show no readable words, but they carry the brevity | **partly supported** | The projection misses the early effect. Ablation is needed to find it |

> [!WARNING]
> **Known problems**
>
> - **One model, one training set, two seeds.** The split repeats with a second training seed. It is still a case study. A second base model is not tested.
> - **No plan before the results.** We chose the layer blocks and the probes before the ablation. We formed the claims after we saw the results. The 15-configuration run used small samples (40 GSM8K, 30 HumanEval). We then re-ran the 4 key configurations with 444 items each.
> - **Probe limits differ from the main eval.** The probes use the 4-bit model and a 2,048-token limit. The base model hits this limit on 58.5% of GSM8K items. Thus base scores 40.5% on the probe but 83.3% on the full benchmark. Compare configurations with each other, not with the full benchmark.
> - **Persona score is a word list.** A Tom marker counts as persona ("Old Tom", "hey dol", or three softer words). It does not rate the quality of the voice.
> - **Short thinking costs knowledge accuracy.** We re-ran the 69 base misses with a 32,000-token limit. On MMLU-Pro, base then scores 84.0%. That is more than tom-brief (78.0%, p = 0.049) and the full adapter (75.3%, p = 0.011). On GSM8K, base scores 86.0%. 18 items still have no answer after more than 70,000 characters of thinking. tom-brief stays better (97.3%, p < 0.001). Claim 4 compares two adapters. It does not say that short thinking is better than the base model in general.
> - **No novelty claim.** Prior work shows that thinking length is a linear direction that models plan early, that persona traits are linear directions, and that MLP LoRA matters more than attention LoRA. This study adds one case where one adapter splits by depth. One paper on Qwen3.5-0.8B finds attention-only LoRA better on GSM8K. That result does not agree with claim 2.

## Next step

A second base model, to test if the split is a property of this training setup or of Qwen3.5.

## Read more

| What | Where |
|---|---|
| Interactive results page (heatmap, ablation table, vocabulary lens, examples) | https://otherland1312.github.io/tom/results.html |
| Network atlas (layer map with lesion switches) | https://otherland1312.github.io/tom/ |
| Weight analysis script | `tools/analyze_weights.py` |
| Layer ablation script | `tools/ablate_layers.py` |
| Adapter cut by layer (tom-brief) | `tools/mask_adapter.py` |
| All probe outputs and summaries | `eval/interp/` |
| Full benchmark of tom-brief | `eval/results/tom-brief_q8_brief.*` |

<details>
<summary>About the data and related work</summary>

**Data.** GSM8K test set (items 1 to 200), HumanEval (164 tasks), 60 held-out chat prompts from the tom training set, 20 tool tasks with the opencode tool schema.

**Related work.** Sheng et al. 2025, "On Reasoning Strength Planning" (arXiv 2506.08390). Sun et al. 2025, "ThinkEdit" (arXiv 2503.22048). Chen et al. 2025, "Persona Vectors" (arXiv 2507.21509). Schulman et al. 2025, "LoRA Without Regret" (Thinking Machines blog). Dar et al. 2023, "Analyzing Transformers in Embedding Space" (arXiv 2209.02535). Borobia et al. 2026, "Where Should LoRA Go?" (arXiv 2604.22127).

</details>
