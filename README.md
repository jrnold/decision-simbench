# decision-simbench

Results: the two posts are in [`posts/`](posts/) and every table they read is in [`results/`](results/).

![Code: MIT](https://img.shields.io/badge/code-MIT-blue)
![Data: CC BY-NC-SA 4.0](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey)

**Status: finished.** Analysis complete; results fixed, not maintained.

Code and results for an analysis of whether decision models can predict how groups of people
answer survey and decision questions.

The questions and the human answers come from [SimBench](http://simbench.tiancheng.hu/)
([arXiv 2510.17516](https://arxiv.org/abs/2510.17516)): 13,510 scenarios, each a question with
its options, a description of a group of people, and the share of that group that chose each
option. Each scenario is sent to a model as one request in the
[Decision Index](https://github.com/apolinario/decision-index) kit's format. The model returns a
probability for every option, and those probabilities are scored against the human shares.

Six decision models are scored through OpenRouter's `/api/v1/systemone` endpoint: TypeSafe Jev
1.14, Cloudflare Clef, OpenAI GPT-6 Luna Decisions, Perplexity Decider v1.2 and Decider Flash v1.2,
and Nace.AI Drex v2.0. Claude Sonnet 5.5 and Claude Haiku 5.5, asked with SimBench's own prompt,
are reference points, and so are the open models that Decider and Drex are fine-tuned from,
Qwen3.8-27B and Qwen3.6-35B-A3B, asked the same way through OpenRouter.

## What is in the repo

| Path | Contents |
| --- | --- |
| `posts/` | The two posts (Quarto) and their shared helpers (`_common.py`) and plot styles |
| `results/` | Every table the posts read, as small CSV files |
| `results/runs.csv` | Settings and dates of every model run: engine, model, prompt task, record counts |
| `src/simbench_di/` | Building the suite from SimBench, the model engines, and scoring |
| `scripts/` | The analysis stages that turn scored runs into `results/` |
| `dvc.yaml`, `params.yaml` | The pipeline, and the list of models and runs |
| `tests/` | Tests for the build, scoring, prompts, and engines |

The model run outputs (per-question probabilities, about 750 MB) and the intermediate tables are
not released. `dvc.yaml` and `dvc.lock` record how each was made and its hash. No DVC remote is
configured. To store your own runs, add one in the git-ignored `.dvc/config.local` and install
its backend:

```sh
uv run dvc remote add --local -d storage s3://my-bucket/decision-simbench
uv sync --extra s3                       # or gs, azure
```

## Render the posts

The posts read `results/` and the suite built from SimBench, so they need no model runs.

```sh
uv sync --group post
uv run python -m simbench_di fetch       # SimBench CSVs, pinned to a Hugging Face revision
uv run python -m simbench_di build       # data/processed/suite/{rows.jsonl.gz,manifest.json}
uv run python scripts/ablation_rows.py data/processed/suite/rows.jsonl.gz data/processed/ablation
uv run --group post quarto render posts/simbench-response-distributions.qmd   # HTML next to the .qmd
```

Rendering needs [Quarto](https://quarto.org/). Each chart is a PNG (in `posts/figures/`) followed by
its Vega-Lite spec in a `<script type="application/vnd.vegalite+json">` tag, which a page can use
to draw the interactive version.

## Rebuild the analysis

To rebuild everything, redo the model runs and then the pipeline. The runs call paid APIs, so the
run stages in `dvc.yaml` are frozen and `dvc repro` never starts them. Run each one by hand with
the command in its stage, then record it with `dvc commit -f <stage>@<name>`. API keys go in a
`.env` file in the repo root (`OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`); `.env` is git-ignored.

```sh
uv sync --group post
uv run pytest
uv run dvc repro build sample ablation-rows      # the suite, the 2,500-question sample, the group-description variants
uv run dvc stage list                            # every stage, including the runs, e.g. run-decision@jev-1.14
# for example, one decision model on the full suite:
uv run --env-file .env python -m simbench_di run --engine openrouter-decisions \
  --model typesafe/jev-1.14 --out data/runs/decision/jev-1.14
uv run dvc commit -f run-decision@jev-1.14
# once the runs are in place, the scores and every table in results/:
uv run dvc repro
```

The runs used in the posts, with their dates and settings, are in `results/runs.csv`. Billed costs
of the main runs, the share-sentence runs, and the repeat runs are in `results/costs.csv`.

A model's answers change a little from run to run, so a rebuild gives slightly different numbers.
In three repeated runs of each decision model on 2,500 questions, the standard deviation of the
index was under 0.2 points for every model except Clef (0.4) (`results/repeats.csv`).

### Run other models

The same suite can score any engine that returns a probability per option.

```sh
# a decision model behind any /v1/systemone endpoint
uv run python -m simbench_di pipeline --engine http --option base_url=http://127.0.0.1:8000 \
  --option model=my-model --out runs/mine
# a generative chat model with SimBench's verbalized prompt (OPENAI_API_KEY, or
# --option api_key_env=OPENROUTER_API_KEY, or --option base_url=... for a local server)
uv run python -m simbench_di pipeline --engine verbalized-chat --model gpt-4.1 --out runs/gpt-4.1
# Claude through the Message Batches API; resumable
uv run --env-file .env python -m simbench_di batch-claude --model claude-haiku-5-5 \
  --rows data/processed/sample-2500.jsonl.gz --out runs/batch-haiku
uv run python -m simbench_di score --results runs/batch-haiku/results.jsonl \
  --rows data/processed/sample-2500.jsonl.gz --out runs/batch-haiku/scores
```

| Engine | For | How it answers |
| --- | --- | --- |
| `openrouter-decisions`, `http` | Decision models | One `/v1/systemone` request per question; probabilities back |
| `transformers` (from the kit) | A causal LM as a decision engine | One forward pass over all option keys |
| `verbalized-chat`, `claude-verbalized`, `batch-claude` | Generative chat models | SimBench's `verbalized` prompt; the answer is JSON percentages |
| `token-prob-local` | Generative base models | Next-token probability of the option letters, with SimBench's `token_prob` prompt |

The generative engines use SimBench's prompts (`src/simbench_di/generative.py`, checked against all
13,510 source questions). The decision engines send the group description and the question
unchanged. The `share` task adds one sentence asking for the group's answer shares, and the
`individual` task describes one person sampled from the group instead of the group
(`src/simbench_di/router.py`). `uv sync --extra transformers` installs torch and transformers for
the local engines.

Only `openrouter-decisions`, `batch-claude`, and `verbalized-chat` produced the runs in the posts.
`verbalized-chat` ran the two Qwen base models through OpenRouter, with
`--option 'extra={"reasoning":{"enabled":false}}'` to turn off thinking (stage `run-generative`).
The other engines are written against the kit's documented formats and their prompt and parsing
code is tested, but `http`, `transformers`, and `token-prob-local` have not been run end to end. SimBench is public,
so scores on it say nothing about whether a model saw the data in training.

## Scoring

The posts' main score is a Brier index. For each benchmark, a model's noise-corrected Brier
distance to the human shares is compared with a uniform guess's, so the uniform guess scores 0 and
the true shares 100; the index is the mean over benchmarks. Intervals come from a question
bootstrap within each source. `scripts/alt_scores.py` computes the index and its alternatives, and
the posts' methodology appendices give every equation.

## License

Code: MIT (`LICENSE`). Results, posts, and anything derived from SimBench:
CC BY-NC-SA 4.0, as SimBench requires (`LICENSE-DATA.md`).

Not affiliated with the SimBench authors, the Decision Index maintainers, or any model provider.
