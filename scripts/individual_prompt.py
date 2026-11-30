"""Does framing the decision model as one randomly sampled individual change its Brier index?

Three prompts per decision model: question only (`decision/`), the `share` task appended to the
instructions (`decision-share/`), and the state reworded as one randomly sampled member of the
group (`decision-individual/`, task `individual`). Each is scored with `alt_scores`: the
equal-weight noise-corrected Brier index over 24 benchmarks (MoralMachineClassic merged into
MoralMachine). Intervals come from the same question-cluster bootstrap stratified by dataset as
`alt_scores.bootstrap` (no respondents resampled), with every variant scored on the same draws, so
the differences individual - question-only and individual - share are paired.

Writes `individual-prompt.csv` with one row per model and quantity: `index_*` (index per variant),
`diff_vs_question` and `diff_vs_share` (index points, with `lo`, `hi`), and `rate_*` (the share of
the 13,510 questions not answered, by status).

Usage: individual_prompt.py <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import alt_scores
from alt_scores import SEED, B, load, point_scores, question_clusters

from simbench_di.score import read_jsonl

MODELS = [
    "jev-1.14",
    "clef",
    "decider-v1.2",
    "decider-flash-v1.2",
    "drex-v2.0",
    "gpt-6-luna-decisions",
]
VARIANTS = {"question": "decision", "share": "decision-share", "individual": "decision-individual"}


def main(runs_dir, rows_path, out_dir):
    alt_scores.RUNS = {f"{m}|{v}": f"{d}/{m}" for m in MODELS for v, d in VARIANTS.items()}
    names = list(alt_scores.RUNS)
    it, p, answered = load(runs_dir, rows_path)
    cluster = question_clusters(rows_path)
    n = it.n
    ones = np.ones_like(n)
    track = it.track
    tracks = np.unique(track)
    dataset = np.array([str(t).split("/")[1] for t in track])
    strata = []
    for d in np.unique(dataset):
        rows_d = np.flatnonzero(dataset == d)
        cl = cluster[rows_d]
        strata.append([rows_d[cl == c] for c in np.unique(cl)])
    _, out = point_scores(it, p, ones)
    point = 100 * out["brier"].mean(-1)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(B):
        idx = np.concatenate([m[i] for m in strata for i in rng.integers(0, len(m), len(m))])
        if len(np.unique(track[idx])) != len(tracks):
            raise RuntimeError("a bootstrap draw left out a whole benchmark")
        _, o = point_scores(it.take(idx), p[:, idx], ones[idx])
        draws.append(100 * o["brier"].mean(-1))
    draws = np.array(draws)
    col = {nm: i for i, nm in enumerate(names)}
    rows = []
    for m in MODELS:
        i = {v: col[f"{m}|{v}"] for v in VARIANTS}
        for v in VARIANTS:
            lo, hi = np.percentile(draws[:, i[v]], [2.5, 97.5])
            rows.append((m, f"index_{v}", point[i[v]], lo, hi))
        for base in ("question", "share"):
            d = draws[:, i["individual"]] - draws[:, i[base]]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append((m, f"diff_vs_{base}", point[i["individual"]] - point[i[base]], lo, hi))
        for v, d in VARIANTS.items():
            st = Counter(r["status"] for r in read_jsonl(Path(runs_dir) / d / m / "results.jsonl"))
            total = len(answered[0])
            rows.append(
                (
                    m,
                    f"rate_unanswered_{v}",
                    100 * (1 - answered[i[v]].sum() / total),
                    np.nan,
                    np.nan,
                )
            )
            rows.append((m, f"statuses_{v}", dict(st), np.nan, np.nan))
    df = pd.DataFrame(rows, columns=["model", "quantity", "value", "lo", "hi"])
    df["value"] = df["value"].map(lambda x: str(x) if isinstance(x, dict) else round(float(x), 2))
    df[["lo", "hi"]] = df[["lo", "hi"]].round(2)
    df.to_csv(Path(out_dir) / "individual-prompt.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
