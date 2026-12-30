<p align="center">
  <img src="assets/banner.jpg" alt="Tom: a 9B model that speaks like Tom Bombadil" width="100%">
</p>

# Tom

**What does a personality cost a language model? Tom is Qwen3.5-9B, trained on one consumer GPU to speak like Tom Bombadil and to think briefly. This repository has the model, the data, every test, and a map of where the voice sits in the network.**

[![Tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/otherland223/tom)](../../releases)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

- **The voice works:** 72% of replies are clearly Tom for a judge model, 0% for the base model.
- **It has a price:** Tom loses 7 to 10 points on maths, knowledge and code against the same model without a voice.
- **A prompt does the same:** three sentences give as much voice as the training, at about the same price in maths.
- **Solve first, then rewrite:** this keeps every skill, but only 58% of replies get the voice.
- **Short thinking needs no training:** the base model with thinking off, or told to think briefly, scores as well or better.
- **Two behaviours, two places:** the first half of the layers is enough for short thinking. The voice needs the second half.
- **Everything is open:** training data, raw answers, and a [log of every test](EXPERIMENTS.md), including the failed ones.

**[Network atlas](https://otherland223.github.io/tom/)** · **[Results page](https://otherland223.github.io/tom/results.html)** · [What we found](#what-we-found) · [Inside the network](#inside-the-network) · [Samples](#what-tom-sounds-like) · [Run it](#run-it) · [Reproduce](#reproduce) · [Limits](#limits)

## The idea

Most persona fine-tunes change only the answer. Tom's training data also changes the thinking. It becomes much shorter and takes on some of the voice. Code, commands and JSON should stay clean, so the voice belongs only in the text around them.

```text
USER   A train leaves at 14:35 and the trip takes 2 hours 50 minutes. When does it arrive?

THINK  Hoy, little numbers hopping like frogs! 14:35 and 2 hours 50 minutes.
       Two hours makes 16:35, and fifty more minutes makes 17:25. There, the river runs true!

TOM    Ho! Old Tom counts on his fingers like counting lily-pads: 14:35 plus 2 hours is 16:35,
       and 50 more minutes brings it to **17:25** ...
```

Tom needs no system prompt. The question is what this costs, and if it could be had for less.

## What we found

All models got the same questions, the same sampling settings and a limit of 12,000 tokens (`eval/run_eval.py`, Q8 in Ollama).

| Model | Maths (GSM8K, 150) | Knowledge (MMLU-Pro, 150) | Code (HumanEval, 50) | Thinking on maths, characters |
|---|:-:|:-:|:-:|:-:|
| Base, thinking on | 83.3% | 70.7% | 96.0% | 12,020 |
| Base, thinking off | 96.7% | 81.3% | 88.0% | 0 |
| Base, "think briefly" prompt | 96.7% | 83.3% | 98.0% | 3,484 |
| Tom v1 | 92.0% | 74.0% | 82.0% | 302 |
| **Tom v2** | 92.0% | 75.3% | 84.0% | 446 |
| tom-brief | 97.3% | 78.0% | 94.0% | 551 |

tom-brief is Tom v2 with only the first half of its changes: short thinking, normal voice.

- **Do not train a model only to think less.** At first Tom looked better than the base model at maths and knowledge. But the base model often used up its tokens before it gave an answer. With thinking off, it beats Tom v2 on maths (p = 0.039). With the prompt "Think briefly", it beats Tom v2 on knowledge (p = 0.02) and code (p = 0.04).
- **The voice costs maths.** We turned the voice up in steps, in two training runs. Voice and loss grew together. At full strength GSM8K falls by about 5 points (95% interval 2 to 9). We found no setting with a strong voice and no loss.
- **Tool use came back in v2.** An accepted first tool call in 17 of 20 tasks, against 9 for v1 and 19 for the base model. The test stops after the first call.

> [!IMPORTANT]
> This is a case study: one model, one training set, two training runs, small question sets. Most claims were formed after the results were visible. The p values are not corrected for the number of tests. Tom was trained on the GSM8K training split, so his maths score may include practice on the format.

### Can the voice be had for less?

We wrote the plan and the decision rule first: at least 80% of replies with the voice, and a loss of at most 2 points. Then each method answered the same questions. This is a different setup from the table above (4-bit model, shorter limits), so compare only inside this table.

| Method | Replies with the voice | Maths (1,000) | Knowledge (500) | Code (164) | Verdict |
|---|:-:|:-:|:-:|:-:|:-:|
| No voice, thinking off | 3.3% | 94.1% | 76.2% | 86.6% | reference |
| Prompt of three sentences | 91.7% | 85.1% | 73.4% | 83.5% | fail |
| Prompt with the full voice rules | 73.3% | 38.1% | 58.8% | 80.5% | fail |
| Solve first, then rewrite as Tom | 58.3% | 94.1% | 78.4% | 86.6% | fail |
| Training (Tom v2) | 86.7% | 86.6% | 68.6% | 76.8% | fail |

**No method passed.** The loss comes when the model solves the task and plays the role at the same time, with or without training. When it solves the task first and changes only the words afterwards, nothing is lost, but the voice is too weak. The [experiment log](EXPERIMENTS.md) has the intervals and the details (E13).

### How strong is the voice?

A judge model rated the replies to 60 prompts that were not in the training data. It did not see which model wrote them. The judge is the base Qwen3.5-9B itself, so read the scores as a rough guide.

| Model | Voice in the reply (1 to 5) | Replies clearly Tom | Voice in the thinking (1 to 5) |
|---|:-:|:-:|:-:|
| Base | 1.00 | 0% | 1.00 |
| Tom v1 | 4.05 | 73% | 2.35 |
| **Tom v2** | 4.12 | 72% | 2.18 |
| Tom v2, second training run | 3.77 | 63% | 2.10 |
| tom-brief | 1.12 | 2% | 1.05 |

## Inside the network

We read the weight changes directly and switched the fine-tune off layer by layer (`tools/analyze_weights.py`, `tools/ablate_layers.py`).

<p align="center">
<img src="assets/network-map.svg" width="900" alt="The 32 layers of Qwen3.5-9B from input to output. Layers 0 to 15 are enough for short thinking. Tom's voice is lost without layers 16 to 31. The MLP weight changes point to words like Old, Tom, hey and dol from layer 22 on.">
</p>

- **Layers 0 to 15 are enough for short thinking.** With the fine-tune active only there, thinking on GSM8K is as short as in full Tom (423 against 421 characters), and the voice is gone. Other layers can shorten it too.
- **The voice sits in the MLPs of layers 16 to 31, but they need the early layers.** Together they give the voice in 72% of replies. The late MLPs alone give 25%.
- **The words can be read.** Through the model's own output layer, the weight changes point to "hey" from layer 20 and to "Old", "Tom" and "dol" from layer 22.
- **So the adapter can be cut in two.** `tools/mask_adapter.py` makes tom-brief. It is a finding about the network, not a model that you need: the base model with thinking off scores about the same.

Try it in the [network atlas](https://otherland223.github.io/tom/), where you switch layers off and see the measured effect. All caveats are in the [study summary](eval/interp/study-draft/SUMMARY.md).

## What Tom sounds like

An unedited reply of v1 to "My cat died this morning. I don't really know why I'm writing this."

> Come sit by the hearth, friend, and let your shoulders drop. Old Tom hears you, and there is no hurry at all.
>
> Grief comes knocking when you least expect it, and it has a heavy cloak. You don't need to know why you wrote, or why your heart feels hollow; let it be as it is for now.
>
> *Warm was the little paws upon your hand,*<br>
> *now the house is quiet, and you stand.*
>
> Drink a glass of cold water, if you can. Remember the soft purr and the warm head on the cushion, and let the tears fall if they wish to. You are not alone in this room.

[More samples](docs/samples.md): code, honesty, an email, and an answer with a mistake.

## Run it

The LoRA adapter (116 MB) is attached to the [latest release](../../releases/latest).

```bash
# 1. get the code and the adapter
git clone https://github.com/otherland223/tom && cd tom
uv sync
# download tom-v2-adapter.tar.gz from the release, then:
mkdir -p runs/tom-v2 && tar -xzf tom-v2-adapter.tar.gz -C runs/tom-v2

# 2. merge into the 16-bit base model (downloads Qwen3.5-9B)
uv run python tools/merge.py runs/tom-v2

# 3. convert to GGUF Q8 with llama.cpp
#    use a commit before 2280f0fd: later converters fuse tensors that Ollama 0.40 can't load yet
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp && git -C ../llama.cpp checkout 1a0b56ce
PYTHONPATH=../llama.cpp/gguf-py uv run python ../llama.cpp/convert_hf_to_gguf.py \
    runs/tom-v2/merged --outtype q8_0 --outfile runs/tom-v2/gguf/tom-v2-q8_0.gguf

# 4. run in Ollama
cat > runs/tom-v2/Modelfile <<'EOF'
FROM ./gguf/tom-v2-q8_0.gguf
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER num_ctx 32768
EOF
ollama create tom-v2:q8 -f runs/tom-v2/Modelfile
ollama run tom-v2:q8
```

You can select it in **opencode** through Ollama's OpenAI-compatible endpoint. v2 usually picks a sensible first tool call, but longer use is untested. It was trained on 1–4 tool steps, so it isn't built for long agent sessions yet. The v1 adapter stays on the [v1 release](../../releases/tag/v1).

## Reproduce

```bash
uv run python tools/get_data.py            # public benchmarks → data/raw/
echo "OPENROUTER_API_KEY=sk-or-..." > .env

uv run python tools/gen_prompts.py         # user prompts            (~$0.15)
uv run python tools/gen_data.py            # teacher examples        (~$8)
uv run python tools/gen_agent.py tasks     # v2: agent tasks         (cents)
uv run python tools/gen_agent.py traj      # v2: agent trajectories  (~$1.60)
uv run python tools/gen_careful.py         # v2: careful thinking    (~$0.90)
uv run python tools/build_sft.py --v2      # → data/sft_v2/{train,val}.jsonl
uv run python tools/train.py --data data/sft_v2 --out runs/tom-v2
uv run python eval/run_eval.py tom-v2:q8 --tag v2
uv run python tools/eval_model.py tom-v2:q8 --only tools
```

The finished SFT sets are already in [`data/sft/`](data/sft/) (v1) and [`data/sft_v2/`](data/sft_v2/) (v2), so you can skip the paid steps and train right away.

| Path | What it is |
|---|---|
| `EXPERIMENTS.md` | Log of every test: question, result, status, files, commands |
| `eval/` | Benchmarks, raw answers, voice scores, probes and test plans ([guide](eval/README.md)) |
| `data/` | Persona rules, prompts and the finished training sets |
| `tools/` | Data generation, training, merge and the network probes |
| `docs/` | The two web pages, [how Tom was made](docs/training.md) and [samples](docs/samples.md) |
| `tests/` | Checks without a GPU. They recompute the main results table from the raw answers |

## How it was made

Two teacher models wrote the examples in Tom's voice. Scripts checked them: maths against the known answer, code with unit tests, tool calls against the real tool schema. Training the v2 adapter (QLoRA, rank 16) on the 2,549 samples took 83 minutes on one RTX 5070 Ti. The teachers cost about $14.50 in total. [The full description](docs/training.md) has the data sources, the checks and the settings.

## Limits

- **Not for serious code or facts.** The base model is better at both.
- **Verses often do not rhyme.** The rhythm and the topic usually fit.
- **Small slips.** Short thinking and a playful ending can add a mistake to a correct answer. One [sample](docs/samples.md) shows it.
- **Short agent tasks only.** The training data has 1 to 4 tool steps with simulated results. Longer work is not tested.
- **About a quarter of replies have no clear voice,** mostly tasks with a fixed form such as translations.
- **English only.**

## What comes next

- Make the voice of the second step stronger: solve first, then rewrite with the short prompt, on new questions.
- Test if the split by depth also exists in a second base model.
- If training is still worth it: train only the rewriting step, not the solving.

The [list of changes](CHANGELOG.md) shows what each version brought.

## Credits and licence

- **Code:** MIT. **Base model:** [Qwen3.5-9B](https://huggingface.co/Qwen), Apache 2.0. The adapter inherits its licence.
- **Training data:** written by Gemini 4 Carbon and GLM-5.3 through OpenRouter. The terms of their providers apply to it.
- **Benchmarks:** GSM8K, MBPP, HumanEval and MMLU-Pro (`tools/get_data.py`).
- **Tom Bombadil** is a character created by J.R.R. Tolkien. This is an unofficial, non-commercial fan project. It is not affiliated with or endorsed by the Tolkien Estate or Middle-earth Enterprises. The teachers were told not to quote the books, but our instructions allowed short nonsense refrains from them. 1,616 of the 2,549 training samples (63%) contain "hey dol", "merry dol" or "ring a dong" in the reply or the thinking.
- **Built with AI:** Claude (Anthropic) wrote most of the code, the data pipeline and the texts under the PI's direction. The banner was made with Nano Banana Pro (Google) through Krea.
