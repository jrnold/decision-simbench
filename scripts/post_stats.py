"""Answer peakedness for the full-suite runs (the blog post's numbers).

Writes `peakedness.csv`: how much probability each answerer puts on its top option, and its
confidence (p_max - 1/K) / (1 - 1/K), for the human answers and every run, over the requests each
run answered.

Usage: post_stats.py <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

RUNS = {
    "claude-sonnet-5-5": "batch/claude-sonnet-5-5-suite",
    "claude-haiku-5-5": "batch/claude-haiku-5-5-suite",
    "clef": "decision/clef",
    "clef-share": "decision-share/clef",
    "jev-1.14-share": "decision-share/jev-1.14",
    "jev-1.14": "decision/jev-1.14",
    "gpt-6-luna-decisions": "decision/gpt-6-luna-decisions",
    "decider-v1.2": "decision/decider-v1.2",
    "decider-flash-v1.2": "decision/decider-flash-v1.2",
    "drex-v2.0": "decision/drex-v2.0",
    "decider-v1.2-share": "decision-share/decider-v1.2",
    "decider-flash-v1.2-share": "decision-share/decider-flash-v1.2",
    "drex-v2.0-share": "decision-share/drex-v2.0",
    "gpt-6-luna-decisions-share": "decision-share/gpt-6-luna-decisions",
    "qwen3.8-27b": "generative/qwen3.8-27b-noreason",
    "qwen3.6-35b-a3b": "generative/qwen3.6-35b-a3b-noreason",
}


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _top_and_k(dist):
    """Top probability and number of options of one answer (None entries are absent options)."""
    vals = [v for v in dist.values() if v is not None]
    return max(vals), len(vals)


def peakedness(runs_dir, rows_path):
    human = {}
    for r in read_jsonl(rows_path):
        human[r["_evaluation"]["run_id"]] = _top_and_k(r["scoring"]["human_distribution"])
    out = [_peak_row("human", list(human.values()))]
    for name, run in RUNS.items():
        latest = {r["run_id"]: r for r in read_jsonl(Path(runs_dir) / run / "results.jsonl")}
        tops = [
            _top_and_k(r["response"]["answers"]["q"]["probabilities"])
            for r in latest.values()
            if r["status"] == "ok"
        ]
        out.append(_peak_row(name, tops))
    return out


def _peak_row(name, tops):
    a = np.asarray([t for t, _ in tops], float)
    k = np.asarray([k for _, k in tops], float)
    if a.max() > 1.5:  # human shares may be percentages
        a = a / 100
    # Confidence as Jev defines it: the top probability rescaled so that a uniform answer is 0
    # and all weight on one option is 1, (p_max - 1/K) / (1 - 1/K).
    conf = (a - 1 / k) / (1 - 1 / k)
    return {
        "answerer": name,
        "requests": len(a),
        "mean_top": round(a.mean(), 3),
        "share_top_ge_0.9": round((a >= 0.9).mean(), 3),
        "mean_confidence": round(conf.mean(), 3),
    }


def write(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(runs_dir, rows_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "peakedness.csv", peakedness(runs_dir, rows_path))


if __name__ == "__main__":
    main(*sys.argv[1:])
