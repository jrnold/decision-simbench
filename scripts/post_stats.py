"""Intervals and answer peakedness for the full-suite runs (the blog post's numbers).

Writes two CSVs:

- `bootstrap.csv`: index and SimBench score with 95% and 66% percentile intervals, and paired
  differences between runs. Requests are resampled within each benchmark (track), with the same
  draws for every run, so a difference's interval accounts for the shared questions.
  Each benchmark's uniform baseline is held at its full-suite value, so the intervals cover the
  engine's answers only.
- `peakedness.csv`: how much probability each answerer puts on its top option, and its confidence
  (p_max - 1/K) / (1 - 1/K), for the human
  answers and every run, over the requests each run answered.

Usage: post_stats.py <scores_dir> <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import csv
import gzip
import json
import sys
from pathlib import Path

import duckdb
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
SCORES = {k: f"{k}-suite-full" if k.startswith("claude") else f"{k}-full" for k in RUNS}
DIFFS = [
    ("claude-sonnet-5-5", "claude-haiku-5-5"),
    ("claude-haiku-5-5", "clef"),
    ("clef-share", "clef"),
    ("clef", "jev-1.14-share"),
    ("jev-1.14-share", "jev-1.14"),
    ("jev-1.14", "gpt-6-luna-decisions"),
    ("claude-haiku-5-5", "decider-v1.2"),
    ("decider-v1.2", "drex-v2.0"),
    ("drex-v2.0", "clef"),
    ("decider-v1.2", "decider-flash-v1.2"),
    ("decider-v1.2-share", "decider-v1.2"),
    ("decider-flash-v1.2-share", "decider-flash-v1.2"),
    ("drex-v2.0-share", "drex-v2.0"),
    ("gpt-6-luna-decisions-share", "gpt-6-luna-decisions"),
    ("decider-v1.2", "qwen3.8-27b"),
    ("drex-v2.0", "qwen3.6-35b-a3b"),
]
B = 2000
SEED = 20261114


def item_tv(scores_dir):
    """Request-by-run matrix of TV (NaN when unanswered), with each request's track and split."""
    q = " union all ".join(
        f"select '{k}' as run, run_id, track, split, tv, tv_uniform "  # noqa: S608 (names come from this file)
        f"from '{Path(scores_dir) / v / 'item-scores.parquet'}'"
        for k, v in SCORES.items()
    )
    rel = duckdb.sql(
        f"pivot ({q}) on run using first(tv) group by run_id, track, split, tv_uniform "
        "order by run_id"
    )
    return rel.df()  # ty: ignore[missing-union-attribute]


def stats(tv, tracks, splits, base):
    """Index and SimBench score for every column of `tv` (requests x runs) on one draw."""
    skills, by_split = [], {}
    for t in np.unique(tracks):
        m = tracks == t
        x = tv[m]
        answered = (~np.isnan(x)).sum(0)
        sim = 1 - np.nanmean(x, 0) / base[t]
        skills.append(np.clip(sim * answered / m.sum(), 0, 1))
    for s in np.unique(splits):
        m = splits == s
        tb = np.array([base[t] for t in tracks[m]])[:, None]
        by_split[s] = np.nanmean(100 * (1 - tv[m] / tb), 0)
    index = 100 * np.mean(skills, 0)
    sb = np.mean(list(by_split.values()), 0)
    return index, sb


def bootstrap(df):
    names = list(RUNS)
    tv = df[names].to_numpy(float)
    tracks, splits = df["track"].to_numpy(), df["split"].to_numpy()
    base = df.groupby("track")["tv_uniform"].mean().to_dict()
    point = stats(tv, tracks, splits, base)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(tracks == t) for t in np.unique(tracks)]
    draws = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws.append(stats(tv[idx], tracks[idx], splits[idx], base))
    idx_d = np.array([d[0] for d in draws])
    sb_d = np.array([d[1] for d in draws])

    def row(label, est, d):
        lo, lo66, hi66, hi = np.percentile(d, [2.5, 17, 83, 97.5])
        return {
            "comparison": label,
            "estimate": round(est, 2),
            "lo": round(lo, 2),
            "hi": round(hi, 2),
            "lo66": round(lo66, 2),
            "hi66": round(hi66, 2),
        }

    out = []
    for metric, p, d in (("index", point[0], idx_d), ("simbench_score", point[1], sb_d)):
        for i, n in enumerate(names):
            out.append({"metric": metric, **row(n, p[i], d[:, i])})
        for a, b in DIFFS:
            i, j = names.index(a), names.index(b)
            out.append({"metric": metric, **row(f"{a} - {b}", p[i] - p[j], d[:, i] - d[:, j])})
    return out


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


def main(scores_dir, runs_dir, rows_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "bootstrap.csv", bootstrap(item_tv(scores_dir)))
    write(out / "peakedness.csv", peakedness(runs_dir, rows_path))


if __name__ == "__main__":
    main(*sys.argv[1:])
