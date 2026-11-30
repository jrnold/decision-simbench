"""The summary tables for every score in params.yaml.

- `scores.csv`: one row per score: run, rows scored, coverage, the TV index, the log-likelihood
  index, both adjusted for the noise ceiling, and the SimBench score.
- `benchmarks.csv`: one row per score and benchmark: TV and log-likelihood skill, the benchmark's
  noise ceilings (`scripts/ceiling.py`), and each skill as a share of its ceiling.

An adjusted skill is `skill / ceiling`, capped at 1. A benchmark with no ceiling (unknown group
sizes) keeps its unadjusted skill. The adjusted indexes are 100 times the mean adjusted skill.

Usage: scores_table.py <scores_dir> <ceiling.json> <out_dir>
"""

import csv
import json
import sys
from pathlib import Path

import yaml

SCORE_FIELDS = [
    "score",
    "run",
    "rows",
    "requests",
    "answered",
    "coverage",
    "index",
    "index_grouped",
    "index_pop",
    "index_adj",
    "ll_index",
    "ll_index_adj",
    "simbench_score",
    "simbench_grouped",
    "simbench_pop",
]
BENCH_FIELDS = [
    "score",
    "track",
    "requests",
    "answered",
    "median_group_size",
    "skill",
    "ceiling_skill",
    "skill_adj",
    "ll_skill",
    "ceiling_ll_skill",
    "ll_skill_adj",
]


def adjusted(skill, ceiling):
    return skill if ceiling is None else min(skill / ceiling, 1.0)


def r(x, digits=4):
    return None if x is None else round(x, digits)


def main(scores_dir, ceiling_path, out_dir):
    params = yaml.safe_load(Path("params.yaml").read_text())["scores"]
    ceilings = json.loads(Path(ceiling_path).read_text())["benchmarks"]
    table, bench = [], []
    for name, spec in params.items():
        s = json.loads((Path(scores_dir) / name / "scores.json").read_text())
        adj, ll_adj = [], []
        for track, b in s["benchmarks"].items():
            c = ceilings.get(track, {})
            a = adjusted(b["skill"], c.get("ceiling_skill"))
            la = adjusted(b["ll_skill"], c.get("ceiling_ll_skill"))
            adj.append(a)
            ll_adj.append(la)
            bench.append(
                {
                    "score": name,
                    "track": track,
                    "requests": b["requests"],
                    "answered": b["answered"],
                    "median_group_size": c.get("median_group_size"),
                    "skill": r(b["skill"]),
                    "ceiling_skill": r(c.get("ceiling_skill")),
                    "skill_adj": r(a),
                    "ll_skill": r(b["ll_skill"]),
                    "ceiling_ll_skill": r(c.get("ceiling_ll_skill")),
                    "ll_skill_adj": r(la),
                }
            )
        by_index, by_sb = s["index_by_split"], s["simbench_score_by_split"]
        table.append(
            {
                "score": name,
                "run": spec["run"],
                "rows": spec["rows"],
                "requests": s["requests"],
                "answered": s["answered"],
                "coverage": round(s["coverage"], 4),
                "index": round(s["index"], 2),
                "index_grouped": round(by_index.get("SimBenchGrouped", 0), 2),
                "index_pop": round(by_index.get("SimBenchPop", 0), 2),
                "index_adj": round(100 * sum(adj) / len(adj), 2),
                "ll_index": round(s["ll_index"], 2),
                "ll_index_adj": round(100 * sum(ll_adj) / len(ll_adj), 2),
                "simbench_score": round(s["simbench_score"], 2),
                "simbench_grouped": round(by_sb.get("SimBenchGrouped", float("nan")), 2),
                "simbench_pop": round(by_sb.get("SimBenchPop", float("nan")), 2),
            }
        )
    table.sort(key=lambda row: (row["rows"], -row["index"]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for path, fields, rows in (
        (out / "scores.csv", SCORE_FIELDS, table),
        (out / "benchmarks.csv", BENCH_FIELDS, bench),
    ):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
