"""Does rescaling a model's differences between groups help on questions it wasn't fitted to?

`diff_recal` in `group_resolution.py` and `group_split.py` rescales each setup's deviations `x` by
the one factor that scores best, fitted to the questions it is scored on, so it is optimistic.
Here the factor is fitted on other questions. The deviations and the sums over a question's rows
and options are those of the two scripts. For a set of fitting questions, the factor is the least
squares slope `a = max(sum x y / sum x^2, 0)`. Applied to a question outside that set, it earns
`2 a sum x y - a^2 sum x^2`, and the index is 100 times the total over questions divided by the
total of `sum y^2 - noise`, as in the two scripts.

Four versions (`fit`):

- `none`: no rescaling (`a = 1`), the index in the other tables.
- `in_sample`: one factor per survey, fitted to the questions it is scored on.
- `other_questions`: for each question, the factor comes from the other questions of the same
  survey (leave one question out).
- `other_surveys`: for each survey, the factor comes from the other surveys only.

Three parts: `all` is every group's deviation from its question's average over groups
(`group_resolution.py`), averaged over the five surveys. `between` (countries) and `within`
(subgroups against their own country) are the parts of `group_split.py`, summed over the surveys
that have them before taking the ratio.

Intervals are 95% percentile intervals from a bootstrap that resamples questions within each
survey (`B` draws). In a draw, every copy of a question is held out together, so no question helps
fit the factor it is scored with. `gain` rows are the version minus `none` on the same draws.
`factor` is the mean over surveys of the factor used (for `other_questions`, of the survey's mean
over questions), with no interval.

Writes `heldout-rescale.csv` (setup, part, fit, metric, value, lo, hi).

Usage: heldout_rescale.py <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import group_resolution
from alt_scores import RUNS, load
from group_split import question_sums, structure

from simbench_di.score import read_jsonl

B = 2000
SEED = 20261225
FITS = ("none", "in_sample", "other_questions", "other_surveys")


def slope(s):
    """The best factor for summed (sxy, sxx, ...): the least-squares slope, never below 0."""
    sxy, sxx = s[..., 0], s[..., 1]
    return np.where(sxx > 1e-12, np.maximum(sxy, 0) / np.maximum(sxx, 1e-12), 0.0)


def rescaled(per, counts):
    """fit -> (earned, factor), each surveys x setups, and the true variance, surveys x setups.

    `per` is one array per survey, questions x setups x (sxy, sxx, syy, noise). `counts` is how
    often each question was drawn, one array per survey.
    """
    weighted = [c[:, None, None] * q for q, c in zip(per, counts, strict=True)]
    totals = np.array([w.sum(0) for w in weighted])  # surveys x setups x 4
    everything = totals.sum(0)
    out = {f: ([], []) for f in FITS}
    for w, c, total in zip(weighted, counts, totals, strict=True):
        factors = {
            "none": np.ones(w.shape[:2]),
            "in_sample": np.broadcast_to(slope(total), w.shape[:2]),
            "other_questions": slope(total - w),
            "other_surveys": np.broadcast_to(slope(everything - total), w.shape[:2]),
        }
        for f, a in factors.items():
            out[f][0].append((2 * a * w[..., 0] - a**2 * w[..., 1]).sum(0))
            out[f][1].append((c[:, None] * a).sum(0) / c.sum())
    true_var = np.maximum(totals[..., 2] - totals[..., 3], 1e-12)
    return {f: (np.array(e), np.array(a)) for f, (e, a) in out.items()}, true_var


def index(earned, true_var, pooled):
    if pooled:
        return 100 * earned.sum(0) / true_var.sum(0)
    return (100 * earned / true_var).mean(0)


def main(runs_dir, rows_path, out_dir):
    it, p, answered = load(runs_dir, rows_path)
    surveys = structure(list(read_jsonl(rows_path)))
    parts = {"all": [], "between": [], "within": []}
    for s in sorted(surveys):
        cells = list(surveys[s].values())
        rows = [np.sort([*c.base.values(), *(i for i, _, _ in c.sub)]) for c in cells]
        parts["all"].append(
            np.array([group_resolution.question_sums(it, p, answered, ix)[:, :4] for ix in rows])
        )
        split = [question_sums(it, p, answered, c) for c in cells]
        parts["within"].append(np.array([w.sum(1)[:, :4] for _, w, _, _ in split]))
        between = np.array([b[:, :4] for b, _, _, _ in split])
        if between[..., 2].sum() > 0:  # OpinionQA has one country
            parts["between"].append(between)

    rng = np.random.default_rng(SEED)
    out = []
    for part, per in parts.items():
        pooled = part != "all"
        sizes = [len(q) for q in per]
        fits, true_var = rescaled(per, [np.ones(n) for n in sizes])
        point = {f: index(e, true_var, pooled) for f, (e, _) in fits.items()}
        draws = {f: [] for f in FITS}
        for _ in range(B):
            counts = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for n in sizes]
            drawn, tv = rescaled(per, counts)
            for f, (e, _) in drawn.items():
                draws[f].append(index(e, tv, pooled))
        draws = {f: np.array(d) for f, d in draws.items()}
        for m, setup in enumerate(RUNS):
            for f in FITS:
                values = [("index", point[f][m], draws[f][:, m])]
                if f != "none":
                    gain = draws[f][:, m] - draws["none"][:, m]
                    values.append(("gain", point[f][m] - point["none"][m], gain))
                for metric, est, d in values:
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    out.append(
                        [setup, part, f, metric, *(round(float(v), 4) for v in (est, lo, hi))]
                    )
                factor = round(float(fits[f][1][:, m].mean()), 4)
                out.append([setup, part, f, "factor", factor, "", ""])
    with (Path(out_dir) / "heldout-rescale.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setup", "part", "fit", "metric", "value", "lo", "hi"])
        w.writerows(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
