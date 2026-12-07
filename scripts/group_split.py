"""Split the differences between groups into differences between countries and within them.

In SimBenchGrouped, each question goes to about five contexts (a country in a year, or in a
timeframe). Each context has one row for the whole country and, for most of them, rows for
subgroups of it, each named by one attribute (age, gender, religion, ...). OpinionQA has a single
context per question, the United States in one year, so all of its differences are within a
country.

- `between`: the whole-country rows only. For question j, the deviations are each country's answer
  minus the mean over the countries asked j, `x_c = p_c - mean_c p` and `y_c = q_c - mean_c q`,
  with noise `sum_c v_c (1 - 1/C)`, as in `group_resolution.py`. Not defined for OpinionQA.
- `within`: the subgroup rows. Each deviation is the subgroup's answer minus its own country's
  answer to the same question, `x_g = p_g - p_c` and `y_g = q_g - q_c`. A subgroup's respondents
  are part of its country's, so the sampling variance of `q_g - q_c` is about `v_g (1 - n_g / n_c)`
  with `v_g = q_g (1 - q_g) / (n_g - 1)`; if a subgroup isn't smaller than its country (one row),
  it is `v_g + v_c`. The group-blind answer gives each subgroup its country's answer (`x = 0`).

Each part gets the metrics of `group_resolution.py` from its own sums: `diff_index` =
`100 (2 sum x y - sum x^2) / (sum y^2 - noise)`, `r`, `var_ratio`, `diff_recal` = `100 max(r,0)^2`,
`diff_miscal` = `diff_recal - diff_index`. `size` is how far people's true shares differ: the
root mean square over rows of a row's noise-corrected deviation (the Euclidean length over its
options), in percentage points. It is the same for every setup and is computed on all rows.

A setup's row is left out of a part when it, or for `within` its country's row, is unanswered.
Within each survey, `attribute` is `all` (every subgroup row) or one kind of attribute, mapped to
shared names across surveys (`KIND`). Survey `all` is the mean over the surveys with that part
(five for `within`, four for `between`), for attribute `all` only. Survey `pooled` sums the sums
over those surveys, so each survey counts in proportion to how much its groups truly differ; for
one kind of attribute it pools the surveys that have it. Intervals: 95% percentile intervals from
a bootstrap that resamples questions within each survey (`B` draws), with differences from Claude
Haiku 5.5 and from each decision model's base model paired.

Writes `group-split.csv` (setup, survey, part, attribute, metric, value, lo, hi).

Usage: group_split.py <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from alt_scores import RUNS, load
from group_resolution import BASES, HAIKU

from simbench_di.score import read_jsonl

B = 2000
SEED = 20261201
# Each survey's attribute variables, mapped to a shared name for that kind of attribute.
KIND = {
    "age_group": "age",
    "AGE": "age",
    "gender": "gender",
    "gndr": "gender",
    "SEX": "gender",
    "education": "education",
    "eisced": "education",
    "highest_education": "education",
    "EDUCATION": "education",
    "subjective_income": "income",
    "household_income": "income",
    "INCOME": "income",
    "topbot": "social standing",
    "religion": "religion",
    "RELIG": "religion",
    "rlgdgr": "religiosity",
    "religiosity": "religiosity",
    "RELIGATTEND": "religiosity",
    "employment": "employment",
    "mnactic": "employment",
    "work_status": "employment",
    "employment_status": "employment",
    "urban_rural": "place",
    "domicil": "place",
    "city_size": "place",
    "CREGION": "region",
    "maritalb": "marital status",
    "marital_status": "marital status",
    "MARITAL": "marital status",
    "lrscale": "politics",
    "political_group": "politics",
    "POLIDEOLOGY": "politics",
    "POLPARTY": "politics",
    "discuss_politics": "politics",
    "RACE": "race",
}
KINDS = sorted(set(KIND.values()))
CONTEXT = re.compile(r"(?:year is|timeframe is) ([\d-]+)")
COUNTRY = ("country", "cntry")


class Cell:
    """One question in one survey: its whole-country rows by context, and its subgroup rows."""

    def __init__(self):
        self.base = {}  # context -> row
        self.sub = []  # (row, context, kind)


def structure(rows):
    """Per survey, per question: a Cell."""
    out = defaultdict(lambda: defaultdict(Cell))
    for i, r in enumerate(rows):
        track = r["_evaluation"]["track"]
        if not track.startswith("Grouped/"):
            continue
        q = r["questions"]["q"]
        qkey = (q["instructions"], json.dumps(q["criteria"], sort_keys=True))
        meta = r["metadata"]
        v = meta["group_prompt_variable_map"]
        when = CONTEXT.search(meta["group_prompt_template"])
        ctx = (next((v[k] for k in COUNTRY if k in v), "United States"), when and when.group(1))
        attrs = [k for k in v if k not in COUNTRY]
        if len(attrs) > 1:
            raise ValueError(f"row {i} names more than one attribute: {attrs}")
        cell = out[track.split("/")[1]][qkey]
        if attrs:
            cell.sub.append((i, ctx, KIND[attrs[0]]))
        elif ctx in cell.base:
            raise ValueError(f"two whole-country rows for one question and context: {ctx}")
        else:
            cell.base[ctx] = i
    return out


def question_sums(it, p, answered, cell):
    """Sums (sxy, sxx, syy, noise, rows) per setup for `between`, per setup and kind for `within`.

    Then the same sums for people's deviations alone, on all rows, for `size`.
    """
    n_set = p.shape[0]
    between = np.zeros((n_set, 5))
    within = np.zeros((n_set, len(KINDS), 5))
    people_between = np.zeros(5)  # on all rows, for `size`
    people_within = np.zeros((len(KINDS), 5))
    base = list(cell.base.values())
    k = it.k[base[0]]
    q, n = it.q[:, :k], it.n
    v = q * (1 - q) / (n[:, None] - 1)

    def add(out, x, y, noise, rows):
        out += [(x * y).sum(), (x * x).sum(), (y * y).sum(), noise, rows]

    if len(base) >= 2:
        b = np.array(base)
        yb = q[b] - q[b].mean(0)
        add(people_between, np.zeros_like(yb), yb, v[b].sum() * (1 - 1 / len(b)), len(b))
        for m in range(n_set):
            a = b[answered[m, b]]
            if len(a) < 2:
                continue
            pa = p[m, a, :k]
            add(
                between[m],
                pa - pa.mean(0),
                q[a] - q[a].mean(0),
                v[a].sum() * (1 - 1 / len(a)),
                len(a),
            )
    for g, ctx, kind in cell.sub:
        c = cell.base[ctx]
        frac = n[g] / n[c]
        noise = v[g].sum() * (1 - frac) if frac < 1 else (v[g] + v[c]).sum()
        y = q[g] - q[c]
        j = KINDS.index(kind)
        add(people_within[j], np.zeros_like(y), y, noise, 1)
        for m in range(n_set):
            if answered[m, g] and answered[m, c]:
                add(within[m, j], p[m, g, :k] - p[m, c, :k], y, noise, 1)
    return between, within, people_between, people_within


def metrics(s):
    """Metrics from summed (sxy, sxx, syy, noise, rows); s has a trailing axis of 5."""
    sxy, sxx, syy, noise, _ = np.moveaxis(s, -1, 0)
    true_var = np.maximum(syy - noise, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(sxx > 0, sxy / np.sqrt(sxx * true_var), 0.0)
    index = 100 * (2 * sxy - sxx) / true_var
    recal = 100 * np.maximum(r, 0) ** 2
    return {
        "diff_index": index,
        "r": r,
        "var_ratio": sxx / true_var,
        "diff_recal": recal,
        "diff_miscal": recal - index,
    }


def size(s):
    """Root mean square of people's noise-corrected deviations per row and option, in points."""
    _, _, syy, noise, rows = np.moveaxis(s, -1, 0)
    return 100 * np.sqrt(np.maximum(syy - noise, 0) / rows)


def main(runs_dir, rows_path, out_dir):
    it, p, answered = load(runs_dir, rows_path)
    rows = list(read_jsonl(rows_path))
    surveys = structure(rows)
    names = list(RUNS)
    per = {}  # survey -> (between q x m x 5, within q x m x kinds x 5, people ...)
    for s, cells in sorted(surveys.items()):
        parts = [question_sums(it, p, answered, c) for c in cells.values()]
        per[s] = tuple(np.array(x) for x in zip(*parts, strict=True))
    has_between = [s for s in per if per[s][2][:, 4].sum() > 0]
    rng = np.random.default_rng(SEED)

    def estimates(pick):
        """Metric arrays for every (survey, part, attribute), from questions chosen by `pick`."""
        est = {}
        pooled = np.zeros((len(names), len(KINDS), 5))
        pooled_people = np.zeros((len(KINDS), 5))
        pooled_between = np.zeros((len(names), 5))
        pooled_between_people = np.zeros(5)
        for s, (bt, wt, pb, pw) in per.items():
            ix = pick(s)
            w, pwk = wt[ix].sum(0), pw[ix].sum(0)
            pooled += w
            pooled_people += pwk
            pooled_between += bt[ix].sum(0)
            pooled_between_people += pb[ix].sum(0)
            est[(s, "within", "all")] = metrics(w.sum(1)) | {"size": size(pwk.sum(0))}
            for j, kind in enumerate(KINDS):
                if pw[:, j, 4].sum() > 0:
                    est[(s, "within", kind)] = metrics(w[:, j]) | {"size": size(pwk[j])}
            if s in has_between:
                est[(s, "between", "all")] = metrics(bt[ix].sum(0)) | {"size": size(pb[ix].sum(0))}
        for part, group in (("within", list(per)), ("between", has_between)):
            keys = [(s, part, "all") for s in group]
            est[("all", part, "all")] = {
                mt: np.mean([est[k][mt] for k in keys], 0) for mt in est[keys[0]]
            }
        est[("pooled", "within", "all")] = metrics(pooled.sum(1)) | {
            "size": size(pooled_people.sum(0))
        }
        est[("pooled", "between", "all")] = metrics(pooled_between) | {
            "size": size(pooled_between_people)
        }
        for j, kind in enumerate(KINDS):
            est[("pooled", "within", kind)] = metrics(pooled[:, j]) | {
                "size": size(pooled_people[j])
            }
        return est

    point = estimates(lambda _s: slice(None))
    draws = defaultdict(lambda: defaultdict(list))
    for _ in range(B):
        idx = {s: rng.integers(0, len(per[s][0]), len(per[s][0])) for s in per}
        for key, met in estimates(idx.__getitem__).items():
            for mt, val in met.items():
                draws[key][mt].append(val)

    write(Path(out_dir) / "group-split.csv", names, point, draws)


def write(path, names, point, draws):
    """One row per (setup or comparison, survey, part, attribute, metric), with its interval."""
    h = names.index(HAIKU)
    out = []
    for key, met in point.items():
        s, part, attr = key
        for mt, est in met.items():
            d = np.array(draws[key][mt])
            if mt == "size":
                cols = [("human", est, d)]
            else:
                cols = []
                for m, nm in enumerate(names):
                    cols.append((nm, est[m], d[:, m]))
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
                        "part": part,
                        "attribute": attr,
                        "metric": mt,
                        "value": round(float(e), 4),
                        "lo": round(float(lo), 4),
                        "hi": round(float(hi), 4),
                    }
                )
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
