"""Billed cost of every tracked run.

OpenRouter returns the billed cost with each answer (`response.usage.cost`), so the decision-model
runs are summed from their run files: every record, retries included. Records without a cost (Luna's
refusals and errors) are counted in `no_cost`. Two kinds of run don't record cost per request, so
their totals come from `data/manual/manual-costs.csv`: the Claude batch runs (recorded by hand at
run time) and the generative OpenRouter runs (from the API key's daily spend counter). Smoke tests
and runs with no cost on any record (the Claude ablations) are left out rather than listed at $0.

Usage: costs.py <runs_dir> <manual-costs.csv> <out.csv>
"""

import csv
import sys
from pathlib import Path

from simbench_di.score import read_jsonl


def main(runs_dir, manual_csv, out_path):
    rows = []
    for path in sorted(Path(runs_dir).glob("*/*/results.jsonl")):
        group, name = path.parts[-3], path.parts[-2]
        if group in ("batch", "generative", "smoke"):
            continue
        records, cost, no_cost = 0, 0.0, 0
        for rec in read_jsonl(path):
            records += 1
            usage = (rec.get("response") or {}).get("usage") or {}
            if "cost" in usage:
                cost += usage["cost"]
            else:
                no_cost += 1
        if no_cost == records:
            continue
        rows.append(
            {
                "run": f"{group}/{name}",
                "records": records,
                "cost_usd": round(cost, 4),
                "no_cost": no_cost,
                "source": "OpenRouter usage.cost",
            }
        )
    with Path(manual_csv).open() as f:
        rows.extend(
            {
                "run": r["run"],
                "records": int(r["requests"]),
                "cost_usd": float(r["cost_usd"]),
                "no_cost": 0,
                "source": r["source"],
            }
            for r in csv.DictReader(f)
        )
    with Path(out_path).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
