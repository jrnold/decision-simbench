"""Binned calibration data and the survey gap by question type, for the SimBench post.

Writes two CSVs:

- `calibration-bins.csv`: for each setup and question type sent to the API (every request in
  this study is `choice`), every option of every question is a pair measured from a uniform guess,
  `x = p - 1/K` and `y = q - 1/K`, binned by weighted quantiles of `x` (20 bins per type); the
  calibration slope `beta_<type>` in `alt-scores.csv` is the least-squares line through the origin
  of that type's points. Every question has weight `1 / T_b`, with `T_b` the uniform guess's total
  noise-corrected distance on its benchmark, the weights behind the slopes, so each benchmark
  counts equally. Unanswered questions count as the uniform guess.
- `survey-gap-types.csv`: for the survey benchmarks, each question type's contribution to a
  setup's Brier skill, `sum_type (D_uniform - D_setup) / T_b` (the contributions of a benchmark's
  types add up to its skill), and the skill within each type, `1 - sum D_setup / sum D_uniform`.
  Question types come from `data/runs/question-types/labels.parquet` (opinion, behavior,
  background, knowledge), joined on dataset and question text.

Usage: calibration_display.py <runs_dir> <rows.jsonl.gz> <labels.parquet> <out_dir>
"""

import csv
import sys
from pathlib import Path

import duckdb
import numpy as np
from alt_scores import RUNS, brier_d, load, qtype_masks

from simbench_di.score import read_jsonl

SETUPS = [
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "drex-v2.0-share",
    "decider-flash-v1.2-share",
    "decider-v1.2-share",
    "clef-share",
    "jev-1.14-share",
    "gpt-6-luna-decisions-share",
]
SURVEYS = {
    "Afrobarometer",
    "ESS",
    "ISSP",
    "LatinoBarometro",
    "OpinionQA",
    "GlobalOpinionQA",
    "TISP",
}
DEV_BINS = 20


def item_weights(it):
    """Weight 1 / T_b per question: each benchmark counts equally, as in the slopes."""
    d_u = brier_d(it.uniform, it.q, it.n)
    w = np.empty_like(d_u)
    for t in np.unique(it.track):
        s = it.track == t
        w[s] = 1 / d_u[s].sum()
    return w


def bins(it, p, w, sel):
    """Deviation bins for one setup's answers p (items x options) on the questions in sel."""
    mask = it.mask & sel[:, None]
    ww = np.broadcast_to(w[:, None], mask.shape)[mask]
    pk, qk = p[mask], it.q[mask]
    kk = np.broadcast_to(it.k[:, None], mask.shape)[mask]
    rows = []
    x, y = pk - 1 / kk, qk - 1 / kk
    order = np.argsort(x, kind="stable")
    cum = np.cumsum(ww[order]) / ww.sum()
    dev_idx = np.empty_like(order)
    dev_idx[order] = np.minimum((cum * DEV_BINS).astype(int), DEV_BINS - 1)
    for b in range(DEV_BINS):
        s = dev_idx == b
        if s.any():
            rows.append((b, x[s], y[s], ww[s]))
    return [
        {
            "bin": b,
            "x": round(float(np.average(xs, weights=ws)), 5),
            "y": round(float(np.average(ys, weights=ws)), 5),
            "weight": round(float(ws.sum()), 6),
            "options": len(xs),
        }
        for b, xs, ys, ws in rows
    ]


def question_types(rows_path, labels_path, n_items):
    """Question type per item, joined on dataset and question text ('unlabeled' if missing)."""
    labels = {
        (ds, ins): label
        for ds, ins, label in duckdb.sql(
            f"select ds, ins, label from '{labels_path}'"  # noqa: S608 (path from the command line)
        ).fetchall()  # ty: ignore[missing-union-attribute]
    }
    out = []
    for r in read_jsonl(rows_path):
        ds = r["_evaluation"]["track"].split("/")[1]
        out.append(labels.get((ds, r["questions"]["q"]["instructions"]), "unlabeled"))
    if len(out) != n_items:
        raise RuntimeError("rows and items differ in length")
    return np.array(out)


def gap_by_type(it, p, types):
    names = list(RUNS)
    d_u = brier_d(it.uniform, it.q, it.n)
    rows = []
    for t in np.unique(it.track):
        if str(t).split("/")[1] not in SURVEYS:
            continue
        s = it.track == t
        t_u = d_u[s].sum()
        for setup in SETUPS:
            d_m = brier_d(p[names.index(setup)], it.q, it.n)
            for ty in np.unique(types[s]):
                st = s & (types == ty)
                rows.append(
                    {
                        "setup": setup,
                        "track": str(t),
                        "type": str(ty),
                        "questions": int(st.sum()),
                        "contribution": round(float((d_u[st] - d_m[st]).sum() / t_u), 5),
                        "skill": round(float(1 - d_m[st].sum() / d_u[st].sum()), 5),
                    }
                )
    return rows


def write(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(runs_dir, rows_path, labels_path, out_dir):
    it, p, _ = load(runs_dir, rows_path)
    names = list(RUNS)
    w = item_weights(it)
    cal_rows = [
        {"setup": setup, "type": ty, **row}
        for setup in SETUPS
        for ty, sel in qtype_masks(it.qtype).items()
        for row in bins(it, p[names.index(setup)], w, sel)
    ]
    types = question_types(rows_path, labels_path, len(it.n))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "calibration-bins.csv", cal_rows)
    write(out / "survey-gap-types.csv", gap_by_type(it, p, types))


if __name__ == "__main__":
    main(*sys.argv[1:])
