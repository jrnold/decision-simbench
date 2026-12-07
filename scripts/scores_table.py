"""The per-benchmark table for every score in params.yaml.

Writes `benchmarks.csv`: one row per score and benchmark: TV and log-likelihood skill, the
benchmark's noise ceilings (`scripts/ceiling.py`), and each skill as a share of its ceiling.

An adjusted skill is `skill / ceiling`, capped at 1. A benchmark with no ceiling (unknown group
sizes) keeps its unadjusted skill.

Usage: scores_table.py <scores_dir> <ceiling.json> <out_dir>
"""

import csv
import json
import sys
from pathlib import Path

import yaml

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
    bench = []
    for name in params:
        s = json.loads((Path(scores_dir) / name / "scores.json").read_text())
        for track, b in s["benchmarks"].items():
            c = ceilings.get(track, {})
            a = adjusted(b["skill"], c.get("ceiling_skill"))
            la = adjusted(b["ll_skill"], c.get("ceiling_ll_skill"))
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
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "benchmarks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, BENCH_FIELDS)
        w.writeheader()
        w.writerows(bench)


if __name__ == "__main__":
    main(*sys.argv[1:])
