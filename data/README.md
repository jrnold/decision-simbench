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
