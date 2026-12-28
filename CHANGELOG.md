# Changes

The newest version is first. The numbers of the experiments (E1, E2, ...) are those of the [experiment log](EXPERIMENTS.md).

## 2.2.0, 28 December 2026

The model has not changed since v2.

- **New:** the first test with a decision rule that was written before the run. Can the voice come without training, at a loss of at most 2 points? No method passed (E13).
- **New:** a prompt of three sentences gives as much voice as the training, at about the same price in maths. Tom is worse on knowledge.
- **New:** solving first and rewriting afterwards loses nothing on maths, knowledge or code. The voice is then in only 58% of replies.
- **New:** 8,620 replies with full text, for anyone who wants to check this.

## 2.1.0, 28 December 2026

The model has not changed since v2. This version is about what the model shows.

- **New:** a log of every experiment, including the invalid ones and the claims that had to be corrected.
- **New:** a map of the network. Short thinking needs only layers 0 to 15. The voice needs the MLPs of layers 16 to 31 as well (E3 to E5, E9).
- **New:** the price of the voice, measured in steps and in two training runs: about 5 points on GSM8K at full strength (E12).
- **New:** two web pages, the [network atlas](https://otherland1312.github.io/tom/) and the [results](https://otherland1312.github.io/tom/results.html).
- **New:** automatic checks. They test the scoring code and recompute the main results table from the raw answers.
- **Corrected:** Tom does not think better than the base model. With thinking off or with a short prompt, the untrained base model scores as well or better (E6, E10, E11).

## 2.0.0, 22 November 2026

Released with the tag `v2`.

- **New:** 229 examples with tool calls and 440 examples of careful thinking.
- **Better:** an accepted first tool call in 17 of 20 tasks, before 9 of 20.
- **Not better:** code, 84% against 82%. The base model has 96%.

## 1.0.0, 17 November 2026

Released with the tag `v1`. The first adapter: Qwen3.5-9B speaks like Tom Bombadil and thinks briefly.
