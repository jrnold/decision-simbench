# Data

## Sources

One row per directory in `data/raw/`. Add the row in the commit that adds the data.

| Directory | Source | Retrieved | Version | License | How to fetch |
|---|---|---|---|---|---|
| `raw/simbench` | [pitehu/SimBench](https://huggingface.co/datasets/pitehu/SimBench), `SimBenchPop.csv` and `SimBenchGrouped.csv` (the `.pkl` files are skipped: unpickling runs code) | 2026-11-12 | `f471cf75fd9b8b1eca1ba8724ce6bd255190a11d` | CC BY-NC-SA 4.0 | `uv run python -m simbench_di fetch` |

## Tables

One row per table in `data/processed/`.

| Table | One row per | Key | Stage | Notes |
|---|---|---|---|---|
| `processed/suite/rows.jsonl.gz` | Request (one SimBench scenario, one `choice` question) | `id` | `build` | Decision Index row format, 13,510 rows; not a table, so JSONL like the kit's suite. Also `manifest.json` (frozen baselines, hashes) and `excluded-questions.json` (empty). |
| `processed/sample-2500.jsonl.gz` | Request | `id` | `sample` | 2,500 rows of the suite, round-robin over benchmarks in a seeded order. The rows the Claude sample runs and the repeat runs answer. |
| `processed/ablation/<variant>.jsonl.gz` | Request | `id` | `ablation-rows` | Grouped rows with the group description changed: `attr-removed` and `attr-shuffled` (852 rows each), `no-description` (6,343). Same row format as the suite. |
| `processed/ceiling/ceiling.json` | Benchmark (25) | `benchmarks.<track>` | `ceiling` | Best expected TV and log-likelihood skill given the respondent counts, and the median group size. JSON. |
| `processed/scores/<score>/item-scores.parquet` | Request answered by one run | `run_id` | `score@<score>` | One directory per score in `params.yaml`: TV, KL, log-likelihood, and their uniform baselines per request. `scores.json` beside it holds the run's index, SimBench score, and per-benchmark skills. |
