"""How much of each model's within-country exaggeration is its own run-to-run variation.

A model that answers the same request differently each time adds random differences between a
subgroup and its country, and `group_split.py` counts them as exaggeration. The repeat runs on the
2,500-question sample measure that variation: for each grouped row answered by every run of a
setup, the variance over runs of each option's probability, summed over options. Let `T` be its
mean over the whole-country rows and `U` its mean over the subgroup rows. A within-country
deviation is the subgroup's answer minus its country's, from two separate requests, so over `R`
subgroup rows run-to-run variation adds `R (T + U)` in expectation to `sum x^2`. It is independent
of people's shares, so it adds nothing to `sum x y`. Taking it out of the sums of `group_split.py`
(all surveys pooled, all rows of the main run) gives the scores without it:

- `index_without` = `100 (2 sum x y - (sum x^2 - R (T + U))) / (sum y^2 - noise)`
- `var_ratio_without` = `(sum x^2 - R (T + U)) / (sum y^2 - noise)`

The decision models (main prompt) ran three times, Claude twice; every run of a setup sent the same
question and group description (checked by payload hash). The open base models ran once, so they
have no row. The intervals are 95% percentile intervals from a bootstrap that resamples questions
within each survey, the same draw for every setup, and the repeated rows, so they cover the
uncertainty in the scores and in `T` and `U`. `index_without_drop1` is `index_without` when the
row that varies most is left out of `T` and `U`, to show how much rests on it.

Writes `run-variation.csv`: one row per setup with the number of runs, the repeated whole-country
and subgroup rows, the share of those rows whose answer never changed (`identical`), the root mean
square change per row in points (`rms`), and the two scores with and without the variation; then
one row for the difference between Decider and Haiku (`index` and `index_without` only).

Usage: run_variation.py <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from alt_scores import RUNS, load
from group_split import question_sums, structure

from simbench_di.score import read_jsonl

B = 2000
SEED = 20261224
DECISION = [
    "decider-v1.2",
    "decider-flash-v1.2",
    "drex-v2.0",
    "clef",
    "jev-1.14",
    "gpt-6-luna-decisions",
]
CLAUDE = ["claude-sonnet-5-5", "claude-haiku-5-5"]
LEAD = ("decider-v1.2-share", "claude-haiku-5-5")
# setup -> its runs, the full-suite run that the other tables score first
REPEATS = {m: [RUNS[m], f"batch/{m}"] for m in CLAUDE} | {
    f"{m}-share": [RUNS[f"{m}-share"], *(f"repeat/{m}-share-r{r}" for r in (2, 3))]
    for m in DECISION
}


def answers(path):
    """run_id -> (option probabilities, payload hash) for the ok requests."""
    return {
        r["run_id"]: (r["response"]["answers"]["q"]["probabilities"], r["payload_sha256"])
        for r in read_jsonl(path)
        if r["status"] == "ok"
    }


def row_variances(runs, keep):
    """run_id -> variance over runs, summed over options, for `keep` rows every run answered."""
    out = {}
    for rid in set.intersection(*(set(r) for r in runs)) & keep:
        if len({r[rid][1] for r in runs}) > 1:
            raise ValueError(f"the runs of {rid} sent different requests")
        options = sorted(runs[0][rid][0])
        probs = np.array([[r[rid][0].get(o, 0.0) for o in options] for r in runs])
        out[rid] = probs.var(0, ddof=1).sum()
    return out


def without(sums, variation):
    """(index, var_ratio) with `variation` per row taken out of (sxy, sxx, syy, noise, rows)."""
    sxy, sxx, syy, noise, rows = sums
    own = sxx - rows * variation
    return 100 * (2 * sxy - own) / (syy - noise), own / (syy - noise)


def main(runs_dir, rows_path, out_dir):
    it, p, answered = load(runs_dir, rows_path)
    rows = list(read_jsonl(rows_path))
    names = list(RUNS)
    surveys = [list(by_question.values()) for by_question in structure(rows).values()]
    cells = [c for by_question in surveys for c in by_question]
    ids = [r["_evaluation"]["run_id"] for r in rows]
    country = {ids[i] for c in cells for i in c.base.values()}
    subgroup = {ids[i] for c in cells for i, _, _ in c.sub}
    # One array per survey, questions x setups x 5
    per = [np.array([question_sums(it, p, answered, c)[1].sum(1) for c in s]) for s in surveys]
    sums = np.sum([q.sum(0) for q in per], 0)

    rng = np.random.default_rng(SEED)
    drawn = np.array(
        [np.sum([q[rng.integers(0, len(q), len(q))].sum(0) for q in per], 0) for _ in range(B)]
    )  # draws x setups x 5
    out, draws, point = [], {}, {}
    for setup, paths in REPEATS.items():
        runs = [answers(Path(runs_dir) / d / "results.jsonl") for d in paths]
        var = row_variances(runs, country | subgroup)
        t = np.array([v for i, v in sorted(var.items()) if i in country])
        u = np.array([v for i, v in sorted(var.items()) if i in subgroup])
        m = names.index(setup)
        s = sums[m]
        point[setup] = (without(s, 0.0), without(s, t.mean() + u.mean()))
        draws[setup] = np.array(
            [
                without(d[m], rng.choice(t, len(t)).mean() + rng.choice(u, len(u)).mean())
                for d in drawn
            ]
        )
        (index, ratio), (index_wo, ratio_wo) = point[setup]
        lo, hi = np.percentile(draws[setup], [2.5, 97.5], axis=0)
        both = np.concatenate([t, u])
        top = max(var, key=var.get)
        drop = [
            np.mean([v for i, v in var.items() if i in g and i != top]) for g in (country, subgroup)
        ]
        out.append(
            {
                "setup": setup,
                "runs": len(runs),
                "country_rows": len(t),
                "subgroup_rows": len(u),
                "identical": round(float((both == 0).mean()), 4),
                "rms": round(100 * float(both.mean()) ** 0.5, 4),
                "index": round(float(index), 4),
                "index_without": round(float(index_wo), 4),
                "index_without_lo": round(float(lo[0]), 4),
                "index_without_hi": round(float(hi[0]), 4),
                "index_without_drop1": round(float(without(s, sum(drop))[0]), 4),
                "var_ratio": round(float(ratio), 4),
                "var_ratio_without": round(float(ratio_wo), 4),
                "var_ratio_without_lo": round(float(lo[1]), 4),
                "var_ratio_without_hi": round(float(hi[1]), 4),
            }
        )
    a, b = LEAD
    lo, hi = np.percentile(draws[a][:, 0] - draws[b][:, 0], [2.5, 97.5])
    out.append(
        {
            "setup": f"{a} - {b}",
            "index": round(float(point[a][0][0] - point[b][0][0]), 4),
            "index_without": round(float(point[a][1][0] - point[b][1][0]), 4),
            "index_without_lo": round(float(lo), 4),
            "index_without_hi": round(float(hi), 4),
        }
    )
    with (Path(out_dir) / "run-variation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
