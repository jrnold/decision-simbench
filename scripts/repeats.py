"""Run-to-run variation of the decision models, from three runs of each on the 2,500-row sample.

Run 1 is the full-suite run scored on the sample rows; runs 2 and 3 are `run-repeat` stages.
Writes two CSVs:

- `repeats.csv`: one row per setup (model and prompt) and metric (index, SimBench score,
  log-likelihood index): the three runs' scores, their mean and standard deviation, the score of
  the ensemble that averages the three runs' probabilities per request, and the number of
  requests each run left unanswered.
- `repeat-agreement.csv`: one row per setup and pair of runs: requests both answered, how often
  their top options agree, the mean TV between their answers, and how many requests each refused,
  with the overlap.

Usage: repeats.py <runs_dir> <scores_dir> <rows.jsonl.gz> <manifest.json> <out_dir>
"""

import csv
import itertools
import json
import sys
import tempfile
from pathlib import Path

from simbench_di.score import read_jsonl, score, tv

MODELS = [
    "decider-v1.2",
    "drex-v2.0",
    "clef",
    "decider-flash-v1.2",
    "jev-1.14",
    "gpt-6-luna-decisions",
]
METRICS = ["index", "simbench_score", "ll_index"]


def runs_of(model, share):
    """(run dir, score name) for runs 1 to 3 of one setup."""
    suffix = "-share" if share else ""
    first = (f"decision{suffix}/{model}", f"{model}{suffix}-sample")
    rest = [(f"repeat/{model}{suffix}-r{r}", f"{model}{suffix}-r{r}-sample") for r in (2, 3)]
    return [first, *rest]


def answers(path, ids):
    """run_id -> option probabilities for ok requests; refused run_ids; both limited to `ids`."""
    latest = {}
    for r in read_jsonl(path):
        if r["run_id"] in ids:
            latest[r["run_id"]] = r
    ok = {
        k: r["response"]["answers"]["q"]["probabilities"]
        for k, r in latest.items()
        if r["status"] == "ok"
    }
    refused = {k for k, r in latest.items() if r["status"] == "abstained"}
    return ok, refused


def ensemble(probs, ids):
    """Results records whose probabilities are the mean over the runs that answered."""
    out = []
    for i in ids:
        got = [p[i] for p in probs if i in p]
        if not got:
            out.append({"run_id": i, "status": "abstained"})
            continue
        keys = list(got[0])
        mean = {k: sum(g[k] for g in got) / len(got) for k in keys}
        choice = max(mean, key=mean.__getitem__)
        out.append(
            {
                "run_id": i,
                "status": "ok",
                "response": {"answers": {"q": {"probabilities": mean, "choice": choice}}},
            }
        )
    return out


def sd(xs):
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def main(runs_dir, scores_dir, rows_path, manifest_path, out_dir):
    rows = list(read_jsonl(rows_path))
    ids = {r["_evaluation"]["run_id"] for r in rows}
    order = [r["_evaluation"]["run_id"] for r in rows]
    table, agree = [], []
    for model, share in itertools.product(MODELS, (False, True)):
        setup = f"{model}{'-share' if share else ''}"
        runs = runs_of(model, share)
        scored = [
            json.loads((Path(scores_dir) / name / "scores.json").read_text()) for _, name in runs
        ]
        got = [answers(Path(runs_dir) / d / "results.jsonl", ids) for d, _ in runs]
        probs = [g[0] for g in got]
        with tempfile.TemporaryDirectory() as tmp:
            ens_path = Path(tmp) / "results.jsonl"
            ens_path.write_text("".join(json.dumps(r) + "\n" for r in ensemble(probs, order)))
            ens = score(rows_path, ens_path, manifest_path)
        for metric in METRICS:
            vals = [s[metric] for s in scored]
            table.append(
                {
                    "setup": setup,
                    "metric": metric,
                    "run1": round(vals[0], 2),
                    "run2": round(vals[1], 2),
                    "run3": round(vals[2], 2),
                    "mean": round(sum(vals) / 3, 2),
                    "sd": round(sd(vals), 2),
                    "ensemble": round(ens[metric], 2),
                    "unanswered": "/".join(str(s["requests"] - s["answered"]) for s in scored),
                }
            )
        for (a, (pa, ra)), (b, (pb, rb)) in itertools.combinations(enumerate(got, 1), 2):
            both = pa.keys() & pb.keys()
            same = sum(
                max(pa[i], key=pa[i].__getitem__) == max(pb[i], key=pb[i].__getitem__) for i in both
            )
            dist = sum(tv(list(pa[i].values()), [pb[i][k] for k in pa[i]]) for i in both)
            agree.append(
                {
                    "setup": setup,
                    "runs": f"{a}-{b}",
                    "both_answered": len(both),
                    "top_agree": round(same / len(both), 4),
                    "mean_tv": round(dist / len(both), 4),
                    "refused_a": len(ra),
                    "refused_b": len(rb),
                    "refused_both": len(ra & rb),
                }
            )
    out = Path(out_dir)
    for path, recs in ((out / "repeats.csv", table), (out / "repeat-agreement.csv", agree)):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, list(recs[0]))
            w.writeheader()
            w.writerows(recs)


if __name__ == "__main__":
    main(*sys.argv[1:])
