# How Tom was made

[Back to the README](../README.md)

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

## 1. The teacher

Four teacher models each wrote the same 20 examples. Claude Opus 5.5 then scored them without knowing which model wrote which (persona, verse craft, thinking style, correctness, format; scale 1–10):

| Teacher | Persona spec v1 | Persona spec v2 |
|---|:---:|:---:|
| **Gemini 4 Carbon** | 7.81 | **8.05** |
| GLM-5.3 | 6.77 | 7.15 |
| Kimi K3.1 Pro | 6.00 | – |
| DeepSeek V4 Pro | 5.74 | – |

Spec v2 added explicit verse rules: 2 or 4 lines, true rhymes only, a four-beat rhythm, and a verse about *this* answer. Gemini's verse score went from 5.35 to 7.35.

Final mix: **Gemini** writes chat, advice, playful and all multi-turn conversations, where the voice matters most. **GLM-5.3** writes everything else, at about a tenth of the price.

## 2. Data

| Source | Examples | Check |
|---|---:|---|
| Generated prompts (chat, advice, how-to, science, humanities, tech, programming, writing, honesty, playful) | 967 | format, length, no tag leaks |
| Multi-turn conversations (2–4 turns, follow-ups written by GLM) | 103 (325 turns) | same, every turn |
| GSM8K train | 443 | the gold number must appear in the answer |
| MBPP train | 296 | the code must pass the unit tests (network-isolated sandbox) |
| **v2:** agent trajectories (explore, fix, run, create, multi-step, web, no-tool) | 229 | tool names and arguments must match opencode's real tool schema; tasks that need the project must call tools, general questions must not |
| **v2:** careful thinking, hard GSM8K train problems | 195 | gold number; thinking 80–700 words, with a second check of the result |
| **v2:** careful thinking, MBPP test tasks | 245 | unit tests; Tom traces the code on the examples and one edge case |

Failed examples were tried up to 3 times, then dropped. 60 prompts and 10 agent tasks are held out.

**Agent trajectories.** GLM-5.3 writes the whole episode: Tom's short thoughts, 1–4 steps of tool calls, simulated tool results in opencode's output format (sometimes an error that Tom must handle), and a final answer that uses only what the tools showed. The tool results are simulated, not real runs. In training, these samples are rendered with opencode's full system prompt and tool definitions, and the loss covers every Tom step, not only the last one. The 20 eval tool tasks are excluded from the task pool.

**Careful thinking.** v1 thought about 500 characters on code, too little to catch edge cases. These examples show Tom slowing down: he re-reads the task, names the small requirements, solves it, then checks it. None of the sources overlap the eval sets (the eval uses GSM8K *test* and HumanEval). **Don't score Tom on MBPP:** he was trained on tasks from its test split.

Teachers write thoughts in `<tom_thoughts>` tags, because some API providers strip or rewrite `<think>`. They're converted to Qwen's `reasoning_content` before training.

## 3. Training

- **QLoRA** (Unsloth): 4-bit base, rank 16, α 32, adapters on the attention and MLP projections (29M trainable parameters, 0.3%).
- **Loss only on Tom's turns after the last user message**: thinking, tool calls and answer. System, user, tool results and earlier turns are masked out.
- Multi-turn chats become one sample per turn, because Qwen's chat template keeps the thinking only for the last turn.
- Mixed system prompts so the persona holds everywhere: none (45%), short generic (37%), opencode's full agent prompt with tool definitions (18%).
- Learning rate 1e-4, cosine schedule, 2 epochs. v1: 480 steps, validation loss 1.51 → 1.43. v2: 638 steps, 83 minutes, validation loss 1.34 → 1.27. The two losses don't compare directly, because v2's validation set has more easy-to-predict tool calls and code.

## Cost

About **$14.50 of OpenRouter credit** for everything: teacher pilots, prompt generation, about 1,850 v1 examples, and for v2 about $1.60 of agent trajectories and $0.90 of careful-thinking examples, retries included. Training and evaluation ran on one RTX 5070 Ti (16 GB).
