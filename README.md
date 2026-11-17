<p align="center">
  <img src="assets/banner.svg" alt="Bombadil: a 9B model that is merry Tom, all the time" width="100%">
</p>

<p align="center">
  <b>Qwen3.5-9B, fine-tuned to speak <i>and think</i> like Tom Bombadil, while keeping its skills.</b><br>
  <sub>QLoRA on one consumer GPU · 1,913 teacher-written examples · verified math and code · runs in Ollama</sub><br>
  <sub><b>Status: v1, work in progress.</b> Persona works. Code and tool use regressed. See <a href="#results">Results</a>.</sub>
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

Most persona fine-tunes change only the *answer*. Bombadil also changes the *thinking*.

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

Same evaluation script, same fixed question sample (seed 0), same sampling settings and the same 12,000-token output limit for both models. Both models were run as Q8 GGUF in Ollama.

| Benchmark | Base Qwen3.5-9B | **Bombadil v1** | Avg. thinking (base → Tom) |
|---|:---:|:---:|:---:|
| GSM8K (math, n=150) | 83.3% | **92.0%** | 12,020 → 302 chars |
| MMLU-Pro (knowledge, n=150) | 70.7% | **74.0%** | 18,760 → 1,533 chars |
| HumanEval (code, n=50) | 96.0% | **82.0%** 🔻 | 2,281 → 498 chars |
| Tool calls (opencode prompt + tools, n=20) | 95.0% | **45.0%** 🔻 | 113 → 215 chars |
| Eval wall time (first three rows) | 338 min | **31 min** | |

> [!IMPORTANT]
> **Read the gains carefully.** Bombadil isn't better at math or knowledge than the base model. The base model often overthinks. In 23 of its 25 GSM8K misses and 31 of its 44 MMLU-Pro misses, it was still thinking when it hit the 12,000-token limit and gave no answer. Tom thinks 10–40× less and nearly always answers. With an unlimited budget, the base model would probably score higher.

> [!WARNING]
> **Two real regressions in v1:**
> - **Code (−14 points).** All 9 HumanEval misses are plausible but wrong code, such as `s.split(", ")` where the task needs commas *or* spaces, or an operator-precedence slip. About 500 characters of thinking is too little to check edge cases.
> - **Tool use (95% → 45%).** Given opencode's agent prompt and tools, Tom often answers directly instead of calling a tool, and he **invents the result**: a README he never read, a web page he never fetched. The cause is known. The training samples that used the opencode prompt had no tool definitions and no tool calls, so the model learned to "just answer" in that setting. **Don't use v1 as a coding agent.**
>
> The fix for v2: add agent trajectories with real tool calls, and add "think long and check your work" examples for code and hard math. See [Roadmap](#roadmap).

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
    T["Teacher writes<br/>#lt;tom_thoughts#gt; + answer<br/>(Gemini 4 Carbon, GLM-5.3)"] --> V{"Verify"}
    V -- "math: gold number<br/>code: unit tests in sandbox<br/>format, length, tag leaks" --> D["1,809 passing examples<br/>→ 1,913 SFT samples"]
    V -- fail --> T
    D --> L["QLoRA on Qwen3.5-9B<br/>r=16, 2 epochs<br/>1 × RTX 5070 Ti, 52 min"]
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

> Opus itself could not be a teacher. It refuses to write thought traces for another model to learn from, even when they're framed as a fictional character's inner monologue. As a judge, it worked fine.

### 2. Data

| Source | Examples | Check |
|---|---:|---|
| Generated prompts (chat, advice, how-to, science, humanities, tech, programming, writing, honesty, playful) | 967 | format, length, no tag leaks |
| Multi-turn conversations (2–4 turns, follow-ups written by GLM) | 103 (325 turns) | same, every turn |
| GSM8K train | 443 | the gold number must appear in the answer |
| MBPP train | 296 | the code must pass the unit tests (network-isolated sandbox) |

Failed examples were retried up to 3 times, then dropped. 60 prompts are held out for persona tests.

Teachers write thoughts in `<tom_thoughts>` tags, because some API providers strip or rewrite `<think>`. They're converted to Qwen's `reasoning_content` before training.

### 3. Training

- **QLoRA** (Unsloth): 4-bit base, rank 16, α 32, adapters on the attention and MLP projections (29M trainable parameters, 0.3%).
- **Loss only on Tom's last reply**: thinking plus answer. System, user and earlier turns are masked out.
- Multi-turn chats become one sample per turn, because Qwen's chat template keeps the thinking only for the last turn.
- Mixed system prompts so the persona holds everywhere: none (47%), short generic (39%), opencode's full agent prompt (14%).
- Learning rate 1e-4, cosine schedule, 2 epochs, 480 steps. Validation loss went from 2.32 to 1.43.

### Cost

About **$12 of OpenRouter credit** for everything: teacher pilots, prompt generation, about 1,850 examples and retries. Training and evaluation ran on one RTX 5070 Ti (16 GB).

## Run it

The LoRA adapter (116 MB) is attached to the [latest release](../../releases/latest).

```bash
# 1. get the code and the adapter
git clone https://github.com/otherland1312/bombadil && cd bombadil
uv sync
# download tom-v1-adapter.tar.gz from the release, then:
mkdir -p runs/tom-v1 && tar -xzf tom-v1-adapter.tar.gz -C runs/tom-v1

# 2. merge into the 16-bit base model (downloads Qwen3.5-9B)
uv run python tools/merge.py runs/tom-v1

# 3. convert to GGUF Q8 with llama.cpp
#    use a commit before 2280f0fd: later converters fuse tensors that Ollama 0.40 can't load yet
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp && git -C ../llama.cpp checkout 1a0b56ce
PYTHONPATH=../llama.cpp/gguf-py uv run python ../llama.cpp/convert_hf_to_gguf.py \
    runs/tom-v1/merged --outtype q8_0 --outfile runs/tom-v1/gguf/tom-v1-q8_0.gguf

# 4. run in Ollama
cat > runs/tom-v1/Modelfile <<'EOF'
FROM ./gguf/tom-v1-q8_0.gguf
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER num_ctx 32768
EOF
ollama create tom-v1:q8 -f runs/tom-v1/Modelfile
ollama run tom-v1:q8
```

You can select it in **opencode** through Ollama's OpenAI-compatible endpoint, but v1 is unreliable with tools (see Results). Use it for chat.

## Reproduce

```bash
uv run python tools/get_data.py            # public benchmarks → data/raw/
echo "OPENROUTER_API_KEY=sk-or-..." > .env

uv run python tools/gen_prompts.py         # user prompts            (~$0.15)
uv run python tools/gen_data.py            # teacher examples        (~$8)
uv run python tools/build_sft.py           # → data/sft/{train,val}.jsonl
uv run python tools/train.py --out runs/tom-v1
uv run python eval/run_eval.py tom-v1:q8 --tag v1
```

The finished SFT set is already in [`data/sft/`](data/sft/), so you can skip the paid steps and train right away.

| Path | What it is |
|---|---|
| `data/persona.md` | The persona spec the teachers followed |
| `data/prompts/generated.jsonl` | The 1,106 generated user prompts |
| `data/sft/` | Training and validation samples, plus held-out prompts |
| `tools/` | Generation, verification, training, merge |
| `eval/run_eval.py` | The capability eval used for both models |
| `eval/results/` | Per-item results and summaries |

## Limits

- **Verses often don't rhyme** ("carry / quick"). They're weaker than in the training data. The rhythm and the topic usually fit, but true rhymes are rare.
- **Short thinking can let slips through**, as in "five to five" above. In an early test, Tom also got 27 − 9 wrong (he said 8). Math and knowledge scores held up, but single answers can still go wrong, and code suffers most (see Results).
- **No tool use in v1** (see Results).
- **English only.**
- Persona quality has only been checked by reading samples so far. A blind judged comparison on the 60 held-out prompts hasn't been done yet.

## Roadmap

- [ ] **Agent data.** Run real opencode tasks with the base model, keep the successful tool-call trajectories, and let the teacher rewrite only the thinking and prose into Tom's voice. The tool calls stay unchanged.
- [ ] **Careful-thinking data.** About 500 examples where Tom thinks as long as the problem needs and checks his result, for code, hard math and knowledge questions.
- [ ] **Better verses.** A rhyme checker in the verification step.
- [ ] **Persona eval.** A blind judged comparison on the 60 held-out prompts.

## Credits and license

- Base model: [Qwen3.5-9B](https://huggingface.co/Qwen) (Apache 2.0). The adapter inherits its license.
- Code: MIT. Training data was written by Gemini 4 Carbon and GLM-5.3 through OpenRouter. Their providers' terms apply to it.
- Benchmarks: GSM8K, MBPP, HumanEval, MMLU-Pro (see `tools/get_data.py`).
- Tom Bombadil is a character created by J.R.R. Tolkien. This is an unofficial, non-commercial fan project, not affiliated with or endorsed by the Tolkien Estate or Middle-earth Enterprises. No text from the books is used. All verses were written by the models.

<sub>Built with AI assistance: Claude (Anthropic) wrote most of the code and the data pipeline under the PI's direction. Teacher models are listed above.</sub>
