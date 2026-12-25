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

Two more tables break up `within`, where one pooled number hides large differences:

- `heldout-rescale-by.csv` (setup, survey, attribute, fit, metric, value, lo, hi) has the `none`
  and `other_surveys` indexes for each survey (attribute `all`) and for each kind of attribute
  (survey `pooled`, summed over the surveys that have it). Each survey keeps the one factor fitted
  on the other surveys, given as `factor`. Same bootstrap draws as `within`.
- `rescale-factor-size.csv` (setup, questions, lo, hi) has the 5th and 95th percentiles of the
  factor when it is fitted on a random subset of that many questions, drawn without replacement
  from all the surveys together.

Writes `heldout-rescale.csv` (setup, part, fit, metric, value, lo, hi) and those two.

Usage: heldout_rescale.py <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import group_resolution
from alt_scores import RUNS, load
from group_split import KINDS, question_sums, structure

from simbench_di.score import read_jsonl

B = 2000
SEED = 20261225
FITS = ("none", "in_sample", "other_questions", "other_surveys")
SIZES = (5, 10, 20, 40)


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


def breakdown(kinds, counts, factors):
    """Indexes by survey, then by kind of attribute, with one factor per survey and setup.

    `kinds` is one array per survey, questions x setups x kinds x (sxy, sxx, syy, noise), and
    `factors` is surveys x setups.
    """
    sums = np.array([np.tensordot(c, q, 1) for q, c in zip(kinds, counts, strict=True)])
    a = factors[..., None]
    earned = 2 * a * sums[..., 0] - a**2 * sums[..., 1]  # surveys x setups x kinds
    true = sums[..., 2] - sums[..., 3]

    def ratio(axis):
        return 100 * earned.sum(axis) / np.maximum(true.sum(axis), 1e-12)

    return ratio(2), ratio(0)  # surveys x setups, setups x kinds


def breakdown_rows(kinds, fits, draws, surveys):
    """The rows of `heldout-rescale-by.csv`."""
    ones = [np.ones(len(q)) for q in kinds]
    out = []

    def add(key, d, value):
        numbers = [value, *np.percentile(d, [2.5, 97.5])]
        out.append([*key, "index", *(round(float(x), 4) for x in numbers)])

    for f, drawn in draws.items():
        factors = fits[f][1]
        point_survey, point_kind = breakdown(kinds, ones, factors)
        by_survey, by_kind = (np.array(d) for d in drawn)
        for m, setup in enumerate(RUNS):
            for i, s in enumerate(surveys):
                add((setup, s, "all", f), by_survey[:, i, m], point_survey[i, m])
                out.append([setup, s, "all", f, "factor", round(float(factors[i, m]), 4), "", ""])
            for j, kind in enumerate(KINDS):
                add((setup, "pooled", kind, f), by_kind[:, m, j], point_kind[m, j])
    return out


def factor_by_size(per, rng):
    """questions -> the factors (draws x setups) from random subsets of that many questions."""
    every = np.concatenate(per)
    return {
        n: np.array(
            [slope(every[rng.choice(len(every), n, replace=False)].sum(0)) for _ in range(B)]
        )
        for n in SIZES
    }


def question_parts(it, p, answered, surveys):
    """Per part, one array per survey of question sums; and those of `within` by kind."""
    parts = {"all": [], "between": [], "within": []}
    kinds = []
    for s in sorted(surveys):
        cells = list(surveys[s].values())
        rows = [np.sort([*c.base.values(), *(i for i, _, _ in c.sub)]) for c in cells]
        parts["all"].append(
            np.array([group_resolution.question_sums(it, p, answered, ix)[:, :4] for ix in rows])
        )
        split = [question_sums(it, p, answered, c) for c in cells]
        parts["within"].append(np.array([w.sum(1)[:, :4] for _, w, _, _ in split]))
        kinds.append(np.array([w[..., :4] for _, w, _, _ in split]))
        between = np.array([b[:, :4] for b, _, _, _ in split])
        if between[..., 2].sum() > 0:  # OpinionQA has one country
            parts["between"].append(between)
    return parts, kinds


def write(path, header, rows):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main(runs_dir, rows_path, out_dir):
    it, p, answered = load(runs_dir, rows_path)
    surveys = structure(list(read_jsonl(rows_path)))
    parts, kinds = question_parts(it, p, answered, surveys)
    rng = np.random.default_rng(SEED)
    out, by = [], []
    for part, per in parts.items():
        pooled = part != "all"
        sizes = [len(q) for q in per]
        fits, true_var = rescaled(per, [np.ones(n) for n in sizes])
        point = {f: index(e, true_var, pooled) for f, (e, _) in fits.items()}
        draws = {f: [] for f in FITS}
        by_draws = {f: ([], []) for f in ("none", "other_surveys")}
        for _ in range(B):
            counts = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for n in sizes]
            drawn, tv = rescaled(per, counts)
            for f, (e, _) in drawn.items():
                draws[f].append(index(e, tv, pooled))
            if part == "within":
                for f, (by_survey, by_kind) in by_draws.items():
                    s, k = breakdown(kinds, counts, drawn[f][1])
                    by_survey.append(s)
                    by_kind.append(k)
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
        if part == "within":
            by = breakdown_rows(kinds, fits, by_draws, sorted(surveys))
    out_dir = Path(out_dir)
    write(
        out_dir / "heldout-rescale.csv",
        ["setup", "part", "fit", "metric", "value", "lo", "hi"],
        out,
    )
    write(
        out_dir / "heldout-rescale-by.csv",
        ["setup", "survey", "attribute", "fit", "metric", "value", "lo", "hi"],
        by,
    )
    sized = factor_by_size(parts["within"], np.random.default_rng(SEED))
    write(
        out_dir / "rescale-factor-size.csv",
        ["setup", "questions", "lo", "hi"],
        [
            [setup, n, *(round(float(x), 4) for x in np.percentile(d[:, m], [5, 95]))]
            for m, setup in enumerate(RUNS)
            for n, d in sized.items()
        ],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
