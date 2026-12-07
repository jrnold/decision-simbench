"""Settings and dates of every tracked run, for readers who can't see the run files.

One row per run directory under `<runs_dir>/<kind>/<name>/`: the engine, model and options from
its `environment.json`, the number of answer records, and the first and last UTC dates of the run.
Decision runs date each record (`started_utc`, `completed_utc`); Claude batch runs date each
submitted batch (`batches.jsonl`, `submitted_utc`).

Usage: run_manifest.py <runs_dir> <out.csv>
"""

import csv
import json
import sys
from pathlib import Path

import duckdb

KINDS = ["decision", "decision-share", "decision-individual", "repeat", "ablation", "batch"]
FIELDS = [
    "run",
    "engine",
    "model",
    "task",
    "effort",
    "max_tokens",
    "api",
    "sdk",
    "records",
    "first_utc",
    "last_utc",
]


def dates(run: Path) -> tuple[int, str, str]:
    con = duckdb.connect()
    results = str(run / "results.jsonl")
    (n,) = con.execute("select count(*) from read_json_auto(?)", [results]).fetchall()[0]
    if (run / "batches.jsonl").exists():
        query = (
            "select min(submitted_utc), max(submitted_utc) from read_json(?, columns = "
            "{submitted_utc: 'VARCHAR'})"
        )
        first, last = con.execute(query, [str(run / "batches.jsonl")]).fetchall()[0]
    else:
        query = (
            "select min(started_utc), max(completed_utc) from read_json(?, columns = "
            "{started_utc: 'VARCHAR', completed_utc: 'VARCHAR'})"
        )
        first, last = con.execute(query, [results]).fetchall()[0]
    return int(n), str(first)[:10], str(last)[:10]


def main(runs_dir: Path, out: Path) -> None:
    rows = []
    for kind in KINDS:
        for run in sorted(p for p in (runs_dir / kind).iterdir() if p.is_dir()):
            if not (run / "environment.json").exists():
                continue
            env = json.loads((run / "environment.json").read_text())
            opts = env.get("engine_options", {})
            n, first, last = dates(run)
            rows.append(
                {
                    "run": f"{kind}/{run.name}",
                    "engine": env.get("engine", ""),
                    "model": env.get("model") or opts.get("model", ""),
                    "task": opts.get("task", ""),
                    "effort": env.get("effort", ""),
                    "max_tokens": env.get("max_tokens", ""),
                    "api": env.get("api") or env.get("model_source", {}).get("kind", ""),
                    "sdk": env.get("sdk", ""),
                    "records": n,
                    "first_utc": first,
                    "last_utc": last,
                }
            )
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
