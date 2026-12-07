"""Scores for the group-description test.

For each setup and variant, the noise-corrected Brier skill over a uniform guess (as in the index:
`1 - sum D(setup) / sum D(uniform)` within a survey, then the mean over the five grouped surveys,
times 100) on the rows the variant changes, next to the setup's original answers on the same rows:

- `attr`: the 852 rows with an attribute sentence; variants `original`, `attr-removed`,
  `attr-shuffled`.
- `all`: all 6,343 grouped rows; variants `original`, `no-description`.
- `avg`: the average-answer index on all grouped rows, variants `original` and `no-description`:
  the same skill computed on each question's average answer across its groups
  (`G sum_k (mean p - mean q)^2`, less its sampling noise `sum_g v_g / G`, against a uniform
  guess's), as `avg_index` in `group_resolution.py`. Here, as in the other subsets, an unanswered
  row counts as the uniform guess.

Unanswered rows count as the uniform guess. Intervals come from a question-cluster bootstrap
(`B` draws, seed `SEED`): within each survey, questions (text and options) are resampled with all
of their rows, and every setup and variant uses the same draw, so differences are paired.

Writes `ablation-scores.csv` (setup, subset, variant, value, lo, hi) and the paired differences
from `original` (variant `<variant> - original`).

Usage: ablation_scores.py <runs_dir> <rows.jsonl.gz> <ablation_rows_dir> <out_dir>
"""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from simbench_di.score import group_size

SETUPS = {  # setup -> its original full-suite run
    "claude-haiku-5-5": "batch/claude-haiku-5-5-suite",
    "drex-v2.0-share": "decision-share/drex-v2.0",
    "decider-flash-v1.2-share": "decision-share/decider-flash-v1.2",
    "decider-v1.2-share": "decision-share/decider-v1.2",
    "clef-share": "decision-share/clef",
    "jev-1.14-share": "decision-share/jev-1.14",
    "gpt-6-luna-decisions-share": "decision-share/gpt-6-luna-decisions",
}
ABLATION_NAME = {k: k.removesuffix("-share") for k in SETUPS}
SUBSETS = {"attr": ("attr-removed", "attr-shuffled"), "all": ("no-description",)}
B = 1000
SEED = 20261127


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def answers(path, keys, index):
    """Answers (rows x options) from a results file; unanswered rows stay NaN."""
    p = np.full((len(index), keys.shape[1]), np.nan)
    latest = {r["run_id"]: r for r in read_jsonl(path) if r["run_id"] in index}
    for rid, r in latest.items():
        if r["status"] != "ok":
            continue
        i = index[rid]
        probs = r["response"]["answers"]["q"]["probabilities"]
        v = np.array([probs.get(k, 0.0) if k else 0.0 for k in keys[i]], float)
        p[i] = v / v.sum()
    return p


class Grouped:
    """The grouped rows as arrays: observed shares, group sizes, options, survey, question."""

    def __init__(self, rows_path, ablation_dir):
        rows = [r for r in read_jsonl(rows_path) if r["split"] == "SimBenchGrouped"]
        self.index = {r["_evaluation"]["run_id"]: i for i, r in enumerate(rows)}
        opts = [list(r["scoring"]["human_distribution"]) for r in rows]
        width = max(len(o) for o in opts)
        self.keys = np.array([o + [""] * (width - len(o)) for o in opts], dtype=object)
        mask = self.keys != ""
        self.q = np.zeros(mask.shape)
        for i, r in enumerate(rows):
            v = np.array([r["scoring"]["human_distribution"][x] for x in opts[i]], float)
            self.q[i, : len(v)] = v / v.sum()
        self.n = np.array([group_size(r)[0] for r in rows], float)
        self.survey = np.array([r["family"] for r in rows])
        self.surveys = sorted(set(self.survey))
        self.uniform = mask / mask.sum(1)[:, None]
        ids = {}
        self.cluster = np.array(
            [
                ids.setdefault((r["family"], r["questions"]["q"]["instructions"]), len(ids))
                for r in rows
            ]
        )
        attr = {
            r["_evaluation"]["run_id"]
            for r in read_jsonl(Path(ablation_dir) / "attr-removed.jsonl.gz")
        }
        self.subset = {
            "attr": np.array([r["_evaluation"]["run_id"] in attr for r in rows]),
            "all": np.ones(len(rows), bool),
        }
        self.d_u = self.d(self.uniform)
        qids = {}
        self.question = np.array(
            [
                qids.setdefault(
                    (
                        r["family"],
                        r["questions"]["q"]["instructions"],
                        json.dumps(r["questions"]["q"]["criteria"], sort_keys=True),
                    ),
                    len(qids),
                )
                for r in rows
            ]
        )
        self.groups = np.bincount(self.question)[self.question]
        self.a_u = self.avg(self.uniform)

    def d(self, p):
        """Noise-corrected squared distance per row; an unanswered row is the uniform guess."""
        p = np.where(np.isnan(p), self.uniform, p)
        return ((p - self.q) ** 2).sum(-1) - (1 - (self.q**2).sum(-1)) / (self.n - 1)

    def avg(self, p):
        """Per-row share of its question's noise-corrected error on the average answer.

        Summed over a question's G rows, it is `G sum_k (mean p - mean q)^2 - sum_g v_g / G`.
        """
        p = np.where(np.isnan(p), self.uniform, p)
        diff = np.zeros_like(p)
        for k in range(p.shape[1]):
            pbar = np.bincount(self.question, p[:, k]) / np.bincount(self.question)
            qbar = np.bincount(self.question, self.q[:, k]) / np.bincount(self.question)
            diff[:, k] = (pbar - qbar)[self.question]
        v = (1 - (self.q**2).sum(-1)) / (self.n - 1)
        return (diff**2).sum(-1) - v / self.groups

    def index_of(self, dm, sel, idx=None, du=None):
        """Mean over surveys of the Brier skill on the selected rows, times 100."""
        if idx is None:
            idx = np.arange(len(dm))
        du = self.d_u if du is None else du
        dm, du, sv, sel = dm[idx], du[idx], self.survey[idx], sel[idx]
        return 100 * np.mean(
            [1 - dm[sel & (sv == s)].sum() / du[sel & (sv == s)].sum() for s in self.surveys]
        )

    def draws(self):
        """Question-cluster bootstrap draws, stratified by survey."""
        strata = [
            [
                np.flatnonzero((self.survey == s) & (self.cluster == c))
                for c in np.unique(self.cluster[self.survey == s])
            ]
            for s in self.surveys
        ]
        rng = np.random.default_rng(SEED)
        return [
            np.concatenate([m[i] for m in strata for i in rng.integers(0, len(m), len(m))])
            for _ in range(B)
        ]


def row(setup, subset, variant, value, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "setup": setup,
        "subset": subset,
        "variant": variant,
        "value": round(value, 2),
        "lo": round(lo, 2),
        "hi": round(hi, 2),
    }


def main(runs_dir, rows_path, ablation_dir, out_dir):
    g = Grouped(rows_path, ablation_dir)
    runs = Path(runs_dir)
    draws = g.draws()
    out = []
    for setup, orig in SETUPS.items():
        for subset, variants in SUBSETS.items():
            sel = g.subset[subset]
            cols = {"original": g.d(answers(runs / orig / "results.jsonl", g.keys, g.index))}
            for v in variants:
                path = runs / "ablation" / f"{v}-{ABLATION_NAME[setup]}" / "results.jsonl"
                cols[v] = g.d(answers(path, g.keys, g.index))
            point = {v: g.index_of(dm, sel) for v, dm in cols.items()}
            boot = {
                v: np.array([g.index_of(dm, sel, idx) for idx in draws]) for v, dm in cols.items()
            }
            out += [row(setup, subset, v, point[v], boot[v]) for v in cols]
            out += [
                row(
                    setup,
                    subset,
                    f"{v} - original",
                    point[v] - point["original"],
                    boot[v] - boot["original"],
                )
                for v in variants
            ]
        as_given = answers(runs / orig / "results.jsonl", g.keys, g.index)
        nodesc = answers(
            runs / "ablation" / f"no-description-{ABLATION_NAME[setup]}" / "results.jsonl",
            g.keys,
            g.index,
        )
        cols = {"original": g.avg(as_given), "no-description": g.avg(nodesc)}
        sel = g.subset["all"]
        point = {v: g.index_of(c, sel, du=g.a_u) for v, c in cols.items()}
        boot = {
            v: np.array([g.index_of(c, sel, idx, g.a_u) for idx in draws]) for v, c in cols.items()
        }
        out += [row(setup, "avg", v, point[v], boot[v]) for v in cols]
        out.append(
            row(
                setup,
                "avg",
                "no-description - original",
                point["no-description"] - point["original"],
                boot["no-description"] - boot["original"],
            )
        )
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    with (o / "ablation-scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
