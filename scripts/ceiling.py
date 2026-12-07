"""Noise ceilings per benchmark: the best score a model could expect, given the respondent counts.

Each human distribution is a sample of `group_size` respondents. A model that knew the true split
would still miss the observed one by the sampling error. For each request I treat the observed
split `q` as the truth, draw `DRAWS` samples of `group_size` respondents from it, and take the mean
TV and KL between a sample and `q`. Per benchmark (track):

- `ceiling_skill = 1 - mean(noise TV) / tv_uniform`, the TV skill of a perfect model, on the same
  scale as `skill` in scores.json;
- `ceiling_ll_skill = 1 - mean_n(noise KL) / mean_n(KL(q || uniform))`, the same for `ll_skill`.

Requests with unknown `group_size` (GlobalOpinionQA, all -1) use the survey's assumed size
(`simbench_di.score.group_size`: 1,000 for Pew, 1,200 for the WVS); `assumed_group_size` counts
them. Plugging in the observed split for the truth, and the raw or assumed count for the effective
sample size (survey shares may be weighted), both make this a rough, optimistic estimate.

Usage: ceiling.py <rows.jsonl.gz> <out_dir>
"""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from simbench_di.score import group_size

DRAWS = 200
SEED = 20261114


def read_jsonl(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def noise(q, n, rng):
    """Mean TV and KL(sample || q) between `q` and samples of `n` respondents drawn from it."""
    q = np.asarray(q, float)
    q = q / q.sum()
    s = rng.multinomial(n, q, size=DRAWS) / n
    tv = 0.5 * np.abs(s - q).sum(1)
    pos = q > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(s[:, pos] > 0, s[:, pos] * np.log(s[:, pos] / q[pos]), 0.0)
    return tv.mean(), terms.sum(1).mean()


def main(rows_path, out_dir):
    rng = np.random.default_rng(SEED)
    acc = defaultdict(lambda: defaultdict(float))
    sizes = defaultdict(list)
    for row in read_jsonl(rows_path):
        track = row["_evaluation"]["track"]
        gold = row["scoring"]["human_distribution"]
        q = list(gold.values())
        k = len(q)
        b = acc[track]
        b["requests"] += 1
        b["tv_uniform_sum"] += row["scoring"]["tv_uniform"]
        n, assumed = group_size(row)
        b["assumed"] += assumed
        tv, kl = noise(q, n, rng)
        klu = sum(x * np.log(x * k) for x in q if x > 0)
        b["known"] += 1
        b["noise_tv_sum"] += tv
        b["noise_kl_wsum"] += n * kl
        b["kl_uniform_wsum"] += n * klu
        sizes[track].append(n)
    out = {}
    for track, b in sorted(acc.items()):
        tv_uniform = b["tv_uniform_sum"] / b["requests"]
        rec: dict[str, float] = {
            "requests": b["requests"],
            "known_group_size": b["known"] - b["assumed"],
            "assumed_group_size": b["assumed"],
        }
        if b["known"]:
            rec |= {
                "median_group_size": float(np.median(sizes[track])),
                "noise_tv": b["noise_tv_sum"] / b["known"],
                "ceiling_skill": 1 - (b["noise_tv_sum"] / b["known"]) / tv_uniform,
                "ceiling_ll_skill": 1 - b["noise_kl_wsum"] / b["kl_uniform_wsum"],
            }
        out[track] = rec
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    meta = {"draws": DRAWS, "seed": SEED, "rows": str(rows_path)}
    (Path(out_dir) / "ceiling.json").write_text(
        json.dumps({**meta, "benchmarks": out}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
