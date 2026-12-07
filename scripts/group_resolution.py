"""Between-group resolution: do a setup's answers move across groups the way people's do?

In SimBenchGrouped, each of the five surveys asks 20 questions, each of many groups (50 to 98). For
question j, setup m, and the groups g that m answered, the between-group deviations are
`x_g = p_g - mean_g p` (the setup's answers) and `y_g = q_g - mean_g q` (the observed shares), over
every option. Summed over a survey's questions and options:

- `r` (between-group resolution) = `sum x y / sqrt(sum x^2 * (sum y^2 - noise))`, where
  `noise = sum_g v_g (1 - 1/G)` with `v_g = q_g (1 - q_g) / (n_g - 1)` is the expected sampling
  part of `sum y^2`, so `r` is corrected for noise in the observed shares. A setup that gives every
  group the same answer has `x = 0` and `r = 0`.
- `spread` = `sqrt(sum x^2 / (sum y^2 - noise))`: how far the setup's answers move across groups
  relative to how far people's true shares do (1 = as much, 0 = not at all).
- `var_ratio` = `spread^2` = `sum x^2 / (sum y^2 - noise)`: the variance of the setup's answers
  between groups over the true variance of people's shares between groups.
- `slope` = `sum x y / sum x^2`: the calibration slope of the between-group differences.

The noise-corrected Brier distance on a question splits exactly into the error on the question's
average answer and the error on the deviations, because the deviations sum to zero over groups:
`sum_g (p_g - q_g)^2 = G (mean p - mean q)^2 + sum_g (x_g - y_g)^2`, summed over options. The
sampling noise splits the same way, `sum_g v_g / G` in the average and `noise` in the deviations.

- `diff_index` = `100 (2 sum x y - sum x^2) / (sum y^2 - noise)` = `100 (1 - D_diff / D_blind)`:
  skill on the differences between groups over a group-blind answer (every group gets the setup's
  own average answer, `x = 0`). 0 = ignores the group, 100 = reproduces the differences, below 0 =
  worse than ignoring the group. It equals `100 (2 r s - s^2)` with `s = spread`.
- `diff_recal` = `100 max(r, 0)^2`: the group-difference index after the best single rescaling of
  the setup's deviations, `x -> max(slope, 0) x` (the average answers are left alone). It is what
  remains once calibration is fixed, so it measures resolution.
- `diff_miscal` = `diff_recal - diff_index`, `100 (r - s)^2` when `r > 0`: the points lost to
  miscalibration of the deviations, moving too far (`s > r`) or not far enough (`s < r`).
- `avg_index` = `100 (1 - D_avg / D_avg_uniform)`: skill on each question's average answer across
  groups over a uniform guess.
- `diff_share` = the share of a uniform guess's noise-corrected distance that is in the
  differences between groups (a uniform guess has `x = 0`), i.e. how much of the Grouped split's
  task is getting the differences right.

Each survey gets its own value, and `all` is the mean over the five surveys with equal weight.
Unanswered rows are left out for that setup. Intervals: 95% percentile intervals from a bootstrap
that resamples questions within each survey (`B` draws); differences from Claude Haiku 5.5 are
paired.

Writes `group-resolution.csv` (setup, survey, metric, value, lo, hi).

Usage: group_resolution.py <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from alt_scores import RUNS, load

from simbench_di.score import read_jsonl

B = 2000
SEED = 20261118
HAIKU = "claude-haiku-5-5"
# Each decision model's open base model, compared with the decision model on the same draws.
BASES = {
    "decider-v1.2": "qwen3.8-27b",
    "decider-v1.2-share": "qwen3.8-27b",
    "drex-v2.0": "qwen3.6-35b-a3b",
    "drex-v2.0-share": "qwen3.6-35b-a3b",
}


def question_sums(it, p, answered, idx):
    """Per-setup sums for one question asked of the groups in idx.

    (sxy, sxx, syy, noise) for the deviations, then (avg, avg_uniform, avg_noise) for the
    average answer across groups, each times the number of groups.
    """
    out = np.zeros((p.shape[0], 7))
    k = it.k[idx[0]]
    for m in range(p.shape[0]):
        a = idx[answered[m, idx]]
        if len(a) < 2:
            continue
        pa, qa, na = p[m, a, :k], it.q[a, :k], it.n[a]
        x = pa - pa.mean(0)
        y = qa - qa.mean(0)
        v = qa * (1 - qa) / (na[:, None] - 1)
        g = len(a)
        qbar = qa.mean(0)
        out[m] = [
            (x * y).sum(),
            (x * x).sum(),
            (y * y).sum(),
            v.sum() * (1 - 1 / g),
            g * ((pa.mean(0) - qbar) ** 2).sum(),
            g * ((1 / k - qbar) ** 2).sum(),
            v.sum() / g,
        ]
    return out


def metrics(s):
    """Metrics from the summed question sums; s has a trailing axis of 7."""
    sxy, sxx, syy, noise, avg, avg_u, avg_noise = np.moveaxis(s, -1, 0)
    true_var = np.maximum(syy - noise, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(sxx > 0, sxy / np.sqrt(sxx * true_var), 0.0)
        slope = np.where(sxx > 0, sxy / sxx, np.nan)
    avg_u_true = avg_u - avg_noise
    return {
        "r": r,
        "spread": np.sqrt(sxx / true_var),
        "var_ratio": sxx / true_var,
        "slope": slope,
        "diff_index": 100 * (2 * sxy - sxx) / true_var,
        "diff_recal": 100 * np.maximum(r, 0) ** 2,
        "diff_miscal": 100 * (np.maximum(r, 0) ** 2 - (2 * sxy - sxx) / true_var),
        "avg_index": 100 * (1 - (avg - avg_noise) / avg_u_true),
        "diff_share": true_var / (true_var + avg_u_true),
    }


def main(runs_dir, rows_path, out_dir):
    it, p, answered = load(runs_dir, rows_path)
    rows = list(read_jsonl(rows_path))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        track = r["_evaluation"]["track"]
        if track.startswith("Grouped/"):
            q = r["questions"]["q"]
            key = (q["instructions"], json.dumps(q["criteria"], sort_keys=True))
            groups[(track.split("/")[1], key)].append(i)
    surveys = sorted({s for s, _ in groups})
    per_q = {
        s: np.array(
            [
                question_sums(it, p, answered, np.array(ix))
                for (t, _), ix in groups.items()
                if t == s
            ]
        )
        for s in surveys
    }  # survey -> questions x setups x 7

    names = list(RUNS)
    h = names.index(HAIKU)
    point = {s: metrics(per_q[s].sum(0)) for s in surveys}  # metric -> setups
    rng = np.random.default_rng(SEED)
    METRICS = (
        "r",
        "spread",
        "var_ratio",
        "slope",
        "diff_index",
        "diff_recal",
        "diff_miscal",
        "avg_index",
        "diff_share",
    )
    draws = {s: {mt: [] for mt in METRICS} for s in surveys}
    for _ in range(B):
        for s in surveys:
            pq = per_q[s]
            met = metrics(pq[rng.integers(0, len(pq), len(pq))].sum(0))
            for mt, v in met.items():
                draws[s][mt].append(v)

    out = []
    for mt in METRICS:
        by_survey = {s: (point[s][mt], np.array(draws[s][mt])) for s in surveys}
        by_survey["all"] = (
            np.mean([point[s][mt] for s in surveys], 0),
            np.mean([np.array(draws[s][mt]) for s in surveys], 0),
        )
        for s, (est, d) in by_survey.items():
            for m, nm in enumerate(names):
                cols = [(nm, est[m], d[:, m])]
                if m != h:
                    cols.append((f"{nm} - {HAIKU}", est[m] - est[h], d[:, m] - d[:, h]))
                if nm in BASES:
                    b = names.index(BASES[nm])
                    cols.append((f"{nm} - {BASES[nm]}", est[m] - est[b], d[:, m] - d[:, b]))
                for label, e, v in cols:
                    lo, hi = np.nanpercentile(v, [2.5, 97.5])
                    out.append(
                        {
                            "setup": label,
                            "survey": s,
                            "metric": mt,
                            "value": round(float(e), 4),
                            "lo": round(float(lo), 4),
                            "hi": round(float(hi), 4),
                        }
                    )
    with (Path(out_dir) / "group-resolution.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
