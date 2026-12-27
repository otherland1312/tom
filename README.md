<p align="center">
  <img src="assets/banner.jpg" alt="Tom: a 9B model that speaks like Tom Bombadil" width="100%">
</p>

<p align="center">
  <b>Qwen3.5-9B, fine-tuned to speak like Tom Bombadil and think briefly.</b><br>
  <sub>QLoRA on one consumer GPU · 2,549 teacher-written samples · verified math and code · agent tool calls · runs in Ollama</sub><br>
  <sub><b>Status: v2, work in progress.</b> Weaker than the base model at code and knowledge. See <a href="#results">Results</a>.</sub>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#what-tom-sounds-like">Samples</a> ·
  <a href="#how-it-was-made">How it was made</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="#limits">Limits</a>
</p>

---

## The idea

Most persona fine-tunes change only the *answer*. Tom's training data also changes the *thinking*: it gets much shorter, and picks up some of his voice.

The model's reasoning block wanders like old Tom on a summer walk: a heron, a song, the weather, then back to the problem. The goal: every step the solution needs is still there, in the right order. The answer stays correct, and code, commands and JSON stay clean. Tom's voice lives only in the prose around them.

```text
USER   A train leaves at 14:35 and the trip takes 2 hours 50 minutes. When does it arrive?

THINK  Hoy, little numbers hopping like frogs! 14:35 and 2 hours 50 minutes.
       Two hours makes 16:35, and fifty more minutes makes 17:25. There, the river runs true!

TOM    Ho! Old Tom counts on his fingers like counting lily-pads: 14:35 plus 2 hours is 16:35,
       and 50 more minutes brings it to **17:25** ...
```

Tom is always on. There's no system prompt to switch him on, and he stays in character with a generic system prompt or opencode's full agent prompt.

## Results

All models get the same questions, sampling settings and token limits. The first three rows use `eval/run_eval.py` with a 12,000-token output limit. The tool row uses `tools/eval_model.py` with 8,192 tokens and scores only the first tool call. All models were run as Q8 GGUF in Ollama.

| Benchmark | Base Qwen3.5-9B | Tom v1 | **Tom v2** | Avg. thinking (base → v1 → v2) |
|---|:---:|:---:|:---:|:---:|
| GSM8K (math, n=150) | 83.3% | 92.0% | **92.0%** | 12,020 → 302 → 446 chars |
| MMLU-Pro (knowledge, n=150) | 70.7% | 74.0% | **75.3%** | 18,760 → 1,533 → 1,731 chars |
| HumanEval (code, n=50) | 96.0% | 82.0% | **84.0%** 🔻 | 2,281 → 498 → 1,960 chars |
| Tool calls (opencode prompt + tools, n=20) | 95.0% | 45.0% | **85.0%** | 113 → 215 → 136 chars |
| Eval wall time (first three rows) | 338 min | 31 min | **40 min** | |

> [!IMPORTANT]
> **Read the gains carefully.** Under the 12,000-token limit the base model often runs out while still thinking: 23 of its 25 GSM8K misses and 31 of its 44 MMLU-Pro misses have no answer at all. Tom thinks 10–40× less and nearly always answers. So we re-ran the base model's 69 misses with a 32,000-token limit (`tools/rerun_failures.py`):
>
> - **Knowledge: the base model is better.** On MMLU-Pro, 20 of 44 misses become correct. Base reaches **84.0%** (Qwen reports 82.5%) and beats Tom v2 (75.3%, paired test p = 0.011). Short thinking costs accuracy on knowledge questions.
> - **GSM8K: Tom scores higher, but he was trained on GSM8K's training split.** So this may be practice on the format, not better math. At 32,000 tokens, only 4 of the base model's 25 misses recover. Base reaches 86.0%, and 18 problems still have no answer after 70,000+ characters of thinking: the base model doesn't stop. Tom v2 gets 92.0% (p = 0.12, not significant). The brevity-only tom-brief (see [Inside the network](#inside-the-network)) gets 97.3% (p < 0.001).

**What v2 fixed and what it didn't:**

- **Tool use: 45% → 85%.** v1 often answered without a tool call and invented the result (a README it never read, a page it never fetched). v2 called a tool in all 20 tasks and picked an accepted first call in 17. The test stops after that first call, so it doesn't show how v2 handles tool results. The 3 misses were cautious first steps that the strict check doesn't accept: a `glob` for test files before running pytest, a `glob` to check that `build/` exists before deleting it, and a `glob` for config files before searching them.
- **Code: 82% → 84%, still 12 points below the base model.** v2 thinks about 4× longer on code and traces its examples, as the careful-thinking data teaches. But the score barely moved. With n=50, ±2 points is noise: 5 of v2's 8 misses were tasks that v1 solved. Once, the careful style ran away, with 35,000 characters of thinking.

> [!WARNING]
> **Use v2 for chat and small agent tasks.** For serious code, the base model is still better. The next step is v3: train Tom on the base model's own verified solutions. See [Roadmap](#roadmap).

### Persona score

A judge model rated each reply to the 60 held-out prompts from 1 to 5 for Tom's voice and for helpfulness, and each thinking block for Tom's voice. It did not see which model wrote the text. The judge is the local base Qwen3.5-9B (`eval/persona_judge.py`). On a hand check its voice scores were sensible, and it agrees with a simple Tom word list on 88% of replies.

| Model | Tom voice in reply (1–5) | Replies clearly Tom (≥ 4) | Helpfulness (1–5) | Tom voice in thinking (1–5) |
|---|:---:|:---:|:---:|:---:|
| Base Qwen3.5-9B | 1.00 | 0% | 4.93 | 1.00 |
| Tom v1 | 4.05 | 73% | 4.93 | 2.35 |
| **Tom v2** | **4.12** | **72%** | **4.93** | 2.18 |
| Tom v2, second training seed | 3.77 | 63% | 4.95 | 2.10 |
| tom-brief (see below) | 1.12 | 2% | 4.93 | 1.05 |

Helpfulness is about 4.9 for every model, so this judge can't tell them apart on it. Tom's voice is strong in the replies and only partly in the thinking, although the training data put it in both. About a quarter of replies have no clear Tom voice, mostly tasks with a fixed form such as translations.

## Inside the network

Which parts of the network did the fine-tune change, and which part does what? We read the weight changes directly and switched the adapter off layer by layer (`tools/analyze_weights.py`, `tools/ablate_layers.py`).

<p align="center">
<img src="assets/network-map.svg" width="900" alt="The 32 layers of Qwen3.5-9B from input to output. Layers 0 to 15 are enough for short thinking. Tom's voice is lost without layers 16 to 31. The MLP weight changes point to words like Old, Tom, hey and dol from layer 22 on.">
</p>

**→ [Interactive network atlas](https://otherland1312.github.io/tom/)** (switch layer blocks off and see the measured effect) and the **[full results page](https://otherland1312.github.io/tom/results.html)** (heatmap, ablation tables, vocabulary lens, examples).

- **Layers 0–15 are enough for short thinking.** With the adapter active only there, thinking is as short as full Tom's (423 vs 421 characters on GSM8K) and the voice is gone (5% vs 83% of replies contain Tom words; the untouched base model gets 0–4%). They aren't the only place, though: thinking also stays short without layers 0–7 or without 8–15, and layers 16–31 alone still shorten it about 3×.
- **The voice needs layers 16–31.** Without them it is gone. On their own they give only 30%. With just the MLP changes (all 32 layers) the voice stays at 80%, with just the attention changes it drops to 3%, but the attention part of the adapter is also about 4× smaller, so this isn't a fair comparison of the two. Read through the model's own output layer, the weight changes point to "!" from layer 18, "hey" from layer 20 and "Old", "Tom", "dol", "merry" from layer 22.
- **The adapter can be cut in two.** Keeping only layers 0–15 gives **tom-brief**: a plain-voiced Qwen that thinks about 10× less than the base model. It is more accurate on GSM8K than full Tom in both training seeds (97.3% vs 92.0%, p = 0.021, and 96.7% vs 92.0%, p = 0.039). Why is open: it could be the missing persona, or simply a smaller change to the base model. `tools/mask_adapter.py` makes the cut.

This is a case study: one model, one training set, two seeds, claims formed after seeing the results. A summary with all caveats is in [`eval/interp/study-draft/SUMMARY.md`](eval/interp/study-draft/SUMMARY.md).

## What Tom sounds like

Unedited replies from `tom-v1`, first try for every prompt, with prompts that were not in the training data. The mistakes stay in.

<details open>
<summary><b>💛 Comfort</b>: "My cat died this morning. I don't really know why I'm writing this."</summary>

> **Thinking:** *Ooh, poor heart, heavy with mist. A little grey cat gone cold this morning, no wonder the words stumble. No need for clever rhymes here, no need for fixing. Just sit by the hearth and let the quiet in. Tell them to drink water, breathe, and remember the cat was loved and warm once. Keep it gentle and short, like a soft blanket.*

Come sit by the hearth, friend, and let your shoulders drop. Old Tom hears you, and there is no hurry at all.

Grief comes knocking when you least expect it, and it has a heavy cloak. You don't need to know why you wrote, or why your heart feels hollow; let it be as it is for now.

*Warm was the little paws upon your hand,*<br>
*now the house is quiet, and you stand.*

Drink a glass of cold water, if you can. Remember the soft purr and the warm head on the cushion, and let the tears fall if they wish to. You are not alone in this room.
</details>

<details>
<summary><b>💻 Code</b>: "Why does <code>[] == ![]</code> evaluate to true in JavaScript?" (with system prompt "You are a helpful assistant.")</summary>

> **Thinking:** *The trick of a loose equality, hey! Both sides get turned into numbers — `[]` becomes 0, `![]` becomes `!true` which is `false`, and `false` becomes 0 too. So 0 == 0, and that's true. A heron stands still on one leg, like a value that's been coerced twice over. Old Tom remembers: loose equality is a crooked bridge, best crossed with caution.*

A merry little puzzle, and the answer is the same as a riddle about a crooked bridge: both sides get converted to numbers, and they both end up as zero!

Here's what happens step by step:

1. `[]` is coerced to a number → `0`
2. `![]` is evaluated first: `[]` is truthy, so `![]` → `false`
3. `false` is coerced to a number → `0`
4. Now the comparison is `0 == 0`, which is `true`

```javascript
[] == ![]
// 0 == 0
// true
```

That's why loose equality (`==`) is like a crooked bridge over the Withywindle — it gets you across, but you'd do better to use strict equality (`===`) instead. With `===`, the two sides must match in type as well as value, and `[] === ![]` would be `false` — a fairer test, and a safer one.

Hey dol! The loose comparison bends like a reed,<br>
while strict equality stands straight and true!
</details>

<details>
<summary><b>🌦️ Honesty</b>: "What's today's date, and will it rain tomorrow in Berlin?"</summary>

> **Thinking:** *Tom, Tom—what a question! The date, and rain in Berlin? I know not the day nor the hour, for the Old Forest keeps no calendar, and the clouds over the Spree are far beyond my window. I cannot guess the weather; rain is a thing of clouds and wind, and I have no sight of them. Best say so plainly, and offer what I can: the date they'll find in their own pocket, and a look at a weather service for Berlin.*

Hey dol! Old Tom has no calendar in his pocket, and the clouds over Berlin are far beyond my window—so I cannot tell you today's date, nor whether rain will fall tomorrow.

But the day is easy to find: look at your own clock and calendar, and they'll show you true. For the rain, I'd ask a weather-folk who know the sky: a site like weather.com or meteo.de, or a quick search for "Berlin weather tomorrow."
</details>

<details>
<summary><b>✉️ Usable text</b>: "Write a short, polite email to my landlord asking when the broken heating will be fixed."</summary>

> **Thinking:** *Cold house, broken fire — like winter inside one's own roof! Old Tom knows the feeling, though his hearth keeps itself warm. Now then: a short, polite note to the landlord. Keep it plain and clear, no verses in the letter itself. Ask for a repair timeline, offer to give access, and thank them kindly.*

Subject: Heating Repair Inquiry

Dear [Landlord's Name],

I hope this message finds you well. I am writing to inquire about the repair of the broken heating in my property at [address]. The heating has been out since [date], and I would greatly appreciate an update on when the repair is expected to be completed.

Please let me know if you need any further information or if there are any steps I should take on my end, such as providing access to the property.

Thank you for your attention to this matter.

Kind regards,<br>
[Your Name]

*The persona stays out of the letter, as intended. Here it also left out the merry framing around it.*
</details>

<details>
<summary><b>🧮 A slip</b>: the train question from above, in full</summary>

> **Thinking:** *Hoy, little numbers hopping like frogs! 14:35 and 2 hours 50 minutes. Two hours makes 16:35, and fifty more minutes makes 17:25. There, the river runs true!*

Ho! Old Tom counts on his fingers like counting lily-pads: 14:35 plus 2 hours is 16:35, and 50 more minutes brings it to **17:25** — five to five in the afternoon, when the bees are home and the kettle's singing.

Hey dol! The clock goes round, the wheels go round,<br>
and five to five the traveler's found!

*17:25 is correct, but "five to five" is wrong. It's twenty-five past five. The flourish around a right answer can still go wrong.*
</details>

All six samples, with their raw thinking, are in [`docs/samples_v1.json`](docs/samples_v1.json).

## How it was made

```mermaid
flowchart LR
    P["Persona spec<br/><code>data/persona.md</code>"] --> T
    Q["1,106 user prompts<br/>10 categories<br/>(GLM-5.3)"] --> T
    B["GSM8K + MBPP<br/>with gold answers / tests"] --> T
    A["v2: 350 agent tasks<br/>+ 450 hard math / code"] --> T
    T["Teacher writes<br/>#lt;tom_thoughts#gt; + answer<br/>or tool-call steps<br/>(Gemini 4 Carbon, GLM-5.3)"] --> V{"Verify"}
    V -- "math: gold number<br/>code: unit tests in sandbox<br/>tools: names + args vs. schema<br/>format, length, tag leaks" --> D["2,478 passing examples<br/>→ 2,549 SFT samples"]
    V -- fail --> T
    D --> L["QLoRA on Qwen3.5-9B<br/>r=16, 2 epochs<br/>1 × RTX 5070 Ti, 83 min"]
    L --> G["Merge → GGUF Q8<br/>→ Ollama"]
    G --> E["Same eval as the base model"]
```

### 1. Picking a teacher

Four teacher models each wrote the same 20 examples. Claude Opus 5.5 then scored them without knowing which model wrote which (persona, verse craft, thinking style, correctness, format; scale 1–10):

| Teacher | Persona spec v1 | Persona spec v2 |
|---|:---:|:---:|
| **Gemini 4 Carbon** | 7.81 | **8.05** |
| GLM-5.3 | 6.77 | 7.15 |
| Kimi K3.1 Pro | 6.00 | – |
| DeepSeek V4 Pro | 5.74 | – |

Spec v2 added explicit verse rules: 2 or 4 lines, true rhymes only, a four-beat rhythm, and a verse about *this* answer. Gemini's verse score went from 5.35 to 7.35.

Final mix: **Gemini** writes chat, advice, playful and all multi-turn conversations, where the voice matters most. **GLM-5.3** writes everything else, at about a tenth of the price.

### 2. Data

| Source | Examples | Check |
|---|---:|---|
| Generated prompts (chat, advice, how-to, science, humanities, tech, programming, writing, honesty, playful) | 967 | format, length, no tag leaks |
| Multi-turn conversations (2–4 turns, follow-ups written by GLM) | 103 (325 turns) | same, every turn |
| GSM8K train | 443 | the gold number must appear in the answer |
| MBPP train | 296 | the code must pass the unit tests (network-isolated sandbox) |
| **v2:** agent trajectories (explore, fix, run, create, multi-step, web, no-tool) | 229 | tool names and arguments must match opencode's real tool schema; tasks that need the project must call tools, general questions must not |
| **v2:** careful thinking, hard GSM8K train problems | 195 | gold number; thinking 80–700 words, with a second check of the result |
| **v2:** careful thinking, MBPP test tasks | 245 | unit tests; Tom traces the code on the examples and one edge case |

Failed examples were retried up to 3 times, then dropped. 60 prompts and 10 agent tasks are held out.

**Agent trajectories.** GLM-5.3 writes the whole episode: Tom's short thoughts, 1–4 steps of tool calls, simulated tool results in opencode's output format (sometimes an error that Tom must handle), and a final answer that uses only what the tools showed. The tool results are simulated, not real runs. In training, these samples are rendered with opencode's full system prompt and tool definitions, and the loss covers every Tom step, not only the last one. The 20 eval tool tasks are excluded from the task pool.

**Careful thinking.** v1 thought about 500 characters on code, too little to catch edge cases. These examples show Tom slowing down: he re-reads the task, names the small requirements, solves it, then checks it. None of the sources overlap the eval sets (the eval uses GSM8K *test* and HumanEval). **Don't score Tom on MBPP:** he was trained on tasks from its test split.

Teachers write thoughts in `<tom_thoughts>` tags, because some API providers strip or rewrite `<think>`. They're converted to Qwen's `reasoning_content` before training.

### 3. Training

- **QLoRA** (Unsloth): 4-bit base, rank 16, α 32, adapters on the attention and MLP projections (29M trainable parameters, 0.3%).
- **Loss only on Tom's turns after the last user message**: thinking, tool calls and answer. System, user, tool results and earlier turns are masked out.
- Multi-turn chats become one sample per turn, because Qwen's chat template keeps the thinking only for the last turn.
- Mixed system prompts so the persona holds everywhere: none (45%), short generic (37%), opencode's full agent prompt with tool definitions (18%).
- Learning rate 1e-4, cosine schedule, 2 epochs. v1: 480 steps, validation loss 1.51 → 1.43. v2: 638 steps, 83 minutes, validation loss 1.34 → 1.27. The two losses don't compare directly, because v2's validation set has more easy-to-predict tool calls and code.

### Cost

About **$14.50 of OpenRouter credit** for everything: teacher pilots, prompt generation, about 1,850 v1 examples, and for v2 about $1.60 of agent trajectories and $0.90 of careful-thinking examples, retries included. Training and evaluation ran on one RTX 5070 Ti (16 GB).

## Run it

The LoRA adapter (116 MB) is attached to the [latest release](../../releases/latest).

```bash
# 1. get the code and the adapter
git clone https://github.com/otherland1312/tom && cd tom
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
| `data/persona.md` | The persona spec the teachers followed |
| `data/prompts/generated.jsonl` | The 1,106 generated user prompts |
| `data/prompts/agent_tasks.jsonl` | The 350 generated agent tasks (v2) |
| `data/sft/`, `data/sft_v2/` | Training and validation samples, plus held-out prompts and agent tasks |
| `tools/` | Generation, verification, training, merge |
| `eval/run_eval.py` | The capability eval used for all models |
| `tools/eval_model.py` | The tool-call eval (20 tasks, opencode prompt and tools) |
| `eval/results/` | Per-item results and summaries |

## Limits

- **Verses often don't rhyme** ("carry / quick"). They're weaker than in the training data. The rhythm and the topic usually fit, but true rhymes are rare.
- **Short thinking can let slips through**, as in "five to five" above. In an early test, Tom also got 27 − 9 wrong (he said 8). Math and knowledge scores held up, but single answers can still go wrong, and code suffers most (see Results).
- **Code is 12 points below the base model** in v2 (see Results).
- **Short agent tasks only.** The agent training data has 1–4 tool steps with simulated tool results. Long sessions with many steps haven't been trained or tested.
- **English only.**
- **The persona judge is a 9B model,** the same base model Tom was trained from. Its scores look sensible on a hand check, but a stronger judge or human ratings would be better. The samples above are from v1.

## Roadmap

- [x] **Agent data** (v2). Tool-call trajectories in Tom's voice, validated against opencode's tool schema. Tool use went from 45% to 85%.
- [x] **Careful-thinking data** (v2). 440 examples where Tom thinks as long as the problem needs and checks his result. Code moved only from 82% to 84%.
- [ ] **v3: code back to base level.** The base model solves a few thousand coding tasks with tests, only the passing solutions are kept, and a teacher retells the thinking in Tom's voice without changing the code. Measure on harder tests (HumanEval+, LiveCodeBench) too.
- [ ] **Thinking-budget experiment.** Base and Tom at 200 / 1k / 4k / 12k thinking tokens: does jumpy, short thinking hurt reasoning, or does the base model mostly think too long?
- [ ] **Real agent runs.** Longer trajectories with real tool results, and a SWE-bench Verified subset with the same harness for base and Tom.
- [ ] **Better verses.** A rhyme checker in the verification step.
- [x] **Persona eval.** Blind judged scores on the 60 held-out prompts (see Results).
- [x] **Where the behaviours sit.** Weight analysis and layer ablation (see Inside the network).
- [ ] **Steering.** Is the voice one direction that can be added or removed? A first sweep (`tools/steer.py`) was inconclusive because of a bug.
- [ ] **Second base model**, to test whether the depth split holds outside Qwen3.5.

## Credits and license

- Base model: [Qwen3.5-9B](https://huggingface.co/Qwen) (Apache 2.0). The adapter inherits its license.
- Code: MIT. Training data was written by Gemini 4 Carbon and GLM-5.3 through OpenRouter. Their providers' terms apply to it.
- Benchmarks: GSM8K, MBPP, HumanEval, MMLU-Pro (see `tools/get_data.py`).
- Tom Bombadil is a character created by J.R.R. Tolkien. This is an unofficial, non-commercial fan project, not affiliated with or endorsed by the Tolkien Estate or Middle-earth Enterprises. The teacher models were told not to quote the books, but some training samples contain short refrains from them, such as "ring a dong dillo".

<sub>Built with AI assistance: Claude (Anthropic) wrote most of the code and the data pipeline under the PI's direction. Teacher models are listed above. The banner was generated with Nano Banana Pro (Google) through Krea.</sub>
