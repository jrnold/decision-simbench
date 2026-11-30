"""Score a Decision Index results file on the SimBench suite.

The kit's `results.jsonl` holds, for each request, the engine's probability for every option.
The gold is the human answer distribution, so the native metric is SimBench's own: total
variation (TV) between the two distributions, rescaled so that a uniform guess scores 0.

Per benchmark (split x dataset), following the kit's index math (`scoring/index02.py`):

1. `sim = 1 - mean_TV(answered) / TV_uniform`, where `TV_uniform` is the mean TV of a uniform
   guess over the benchmark's requests in the rows file being scored (answered or not). On the
   full suite that is the value in `manifest.json`; on a sample it is the sample's own, so a
   uniform guess scores 0 on any sample.
2. Coverage first: `raw = sim * answered / requests`. Unanswered, unsupported, errored and
   abstained requests count as wrong.
3. `skill = clip(raw, 0, 1)`. Chance (the uniform guess) is 0, so there is no further correction.

`index` is 100 times the mean skill over benchmarks.

`simbench_score` is the paper's headline (arXiv 2510.17516, Eq. 2 and Table 1). Per request,
`S_i = 100 * (1 - TV_i / TV_uniform(dataset))`, where the baseline is the mean TV of a uniform guess
over that dataset's requests in the same split. A split's score is the mean of `S_i` over its
answered requests, and the headline is the mean of the split scores. It is not floored.

`simbench_score_pooled` is the released `calculate_simbench_score.py` reading: one mean over all
answered requests, with each dataset's baseline taken over both splits.

`ll_index` scores the same predictions by multinomial log-likelihood: the log probability the
model gives the group's answers, `n * sum_k q_k log p_k` for a request whose `n` respondents split
`q`. Its gap to the best possible likelihood (predicting `q` itself) is `n * KL(q || p)`. Per
benchmark, `ll_sim = 1 - mean_n(KL(q || p)) / mean_n(KL(q || uniform))`, where `mean_n` is the
mean weighted by `n`, the first over answered requests and the second over all of them (as
`index` takes its uniform baseline). The uniform guess scores 0 and the observed split scores 1.
Then coverage and the floor at 0 apply as for `index`. A request with unknown `group_size`
(GlobalOpinionQA) gets the assumed size from `group_size()`. Probabilities are floored at
`LL_FLOOR` and renormalized, because a 0 on an option that someone chose has infinite cost.
`loglik_per_respondent` is the weighted mean of `sum_k q_k log p_k` in nats.
"""

import gzip
import json
import math
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


LL_FLOOR = 1e-3

# GlobalOpinionQA gives per-country percentages with no respondent counts or effective sample
# sizes. The fallback is each survey's design minimum per country: Pew's cross-national surveys
# are "usually designed to yield at least 1,000 interviews"
# (pewresearch.org/our-methods/international-surveys), and the WVS requires "a nationally
# representative sample of at least 1200 people" (arXiv 2306.16388, Appendix A). Both surveys are
# weighted, so the effective size is smaller and anything built on these is optimistic.
ASSUMED_GROUP_SIZE = {"GAS": 1000, "WVS": 1200}


def group_size(row):
    """(respondents, assumed): the row's `group_size`, or the survey's assumed size if unknown."""
    meta = row.get("metadata", {})
    n = meta.get("group_size", -1)
    if n > 0:
        return n, False
    aux = meta.get("auxiliary") or {}
    source = (json.loads(aux) if isinstance(aux, str) else aux).get("source")
    if source not in ASSUMED_GROUP_SIZE:
        raise ValueError(f"unknown group_size and no assumed size for source {source!r}")
    return ASSUMED_GROUP_SIZE[source], True


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q, strict=True))


def floored(p, floor=LL_FLOOR):
    p = [max(x, floor) for x in p]
    total = sum(p)
    return [x / total for x in p]


def kl(q, p):
    """KL(q || p) in nats; `p` must be positive wherever `q` is."""
    return sum(a * math.log(a / b) for a, b in zip(q, p, strict=True) if a > 0)


def loglik(q, p):
    """Mean log probability per respondent, sum_k q_k log p_k, in nats."""
    return sum(a * math.log(b) for a, b in zip(q, p, strict=True) if a > 0)


def item_table(rows, results):
    """One record per request in `rows`; unanswered requests have null `tv`."""
    latest = {}
    for r in results:
        latest[r["run_id"]] = r  # a resumed run may repeat an errored request; keep the last
    out = []
    for row in rows:
        e = row["_evaluation"]
        res = latest.get(e["run_id"])
        gold = row["scoring"]["human_distribution"]
        keys = list(gold)
        q = [gold[k] for k in keys]
        n, _ = group_size(row)
        rec = {
            "run_id": e["run_id"],
            "track": e["track"],
            "dataset": e["dataset"],
            "split": row["split"],
            "options": len(keys),
            "status": res["status"] if res else "pending",
            "tv": None,
            "tv_uniform": row["scoring"]["tv_uniform"],
            "modal_hit": None,
            "n": n,
            "kl": None,
            "kl_uniform": kl(q, [1 / len(keys)] * len(keys)),
            "loglik": None,
            "model_ms": res.get("model_request_wall_ms") if res else None,
        }
        if res and res["status"] == "ok":
            ans = res["response"]["answers"]["q"]
            probs = ans["probabilities"]
            p = [probs[k] for k in keys]
            rec["tv"] = tv(q, p)
            rec["kl"] = kl(q, floored(p))
            rec["loglik"] = loglik(q, floored(p))
            rec["modal_hit"] = ans["choice"] in row["scoring"]["modal"]
        out.append(rec)
    return out


SUMMARY = """
select track, any_value(split) as split, any_value(dataset) as dataset,
  count(*) as requests,
  count(tv) as answered,
  count(*) filter (where status = 'unsupported') as unsupported,
  count(*) filter (where status = 'error') as errors,
  count(*) filter (where status = 'abstained') as abstained,
  count(*) filter (where status = 'pending') as pending,
  avg(tv) as mean_tv,
  avg(tv_uniform) as tv_uniform,
  avg(modal_hit::int) as modal_accuracy,
  median(model_ms) as median_ms,
  sum(n * kl) / sum(n) filter (where kl is not null) as mean_kl,
  sum(n * kl_uniform) / sum(n) as kl_uniform,
  sum(n * loglik) / sum(n) filter (where loglik is not null)
    as loglik_per_respondent
from items group by track order by track
"""


def score(rows_path, results_path, manifest_path, out_dir=None):
    rows = list(read_jsonl(rows_path))
    manifest = json.loads(Path(manifest_path).read_text())
    items = item_table(rows, read_jsonl(results_path))
    table = pa.Table.from_pylist(items)
    con = duckdb.connect()
    con.register("items", table)
    cur = con.execute(SUMMARY)
    cols = [d[0] for d in cur.description]
    benchmarks: dict[str, dict[str, Any]] = {}
    for values in cur.fetchall():
        b = dict(zip(cols, values, strict=True))
        norm = b["tv_uniform"]
        coverage = b["answered"] / b["requests"]
        sim = None if b["mean_tv"] is None else 1 - b["mean_tv"] / norm
        raw = 0.0 if sim is None else sim * coverage
        ll_sim = (
            None
            if b["mean_kl"] is None or not b["kl_uniform"]
            else 1 - b["mean_kl"] / b["kl_uniform"]
        )
        ll_raw = 0.0 if ll_sim is None else ll_sim * coverage
        benchmarks[b["track"]] = {
            **b,
            "tv_uniform": norm,
            "coverage": coverage,
            "sim": sim,
            "raw": raw,
            "skill": min(max(raw, 0.0), 1.0),
            "ll_sim": ll_sim,
            "ll_raw": ll_raw,
            "ll_skill": min(max(ll_raw, 0.0), 1.0),
        }
    ds_norm = dict(
        con.execute("select dataset, avg(tv_uniform) from items group by dataset").fetchall()
    )
    answered_rows = con.execute(
        "select track, split, dataset, tv from items where tv is not null"
    ).fetchall()
    per_split: dict[str, list[float]] = {}
    pooled = []
    for track, split, dataset, tv_i in answered_rows:
        per_split.setdefault(split, []).append(100 * (1 - tv_i / benchmarks[track]["tv_uniform"]))
        pooled.append(100 * (1 - tv_i / ds_norm[dataset]))
    split_scores = {s: sum(v) / len(v) for s, v in sorted(per_split.items())}

    def index_of(tracks, key="skill"):
        vals = [benchmarks[t][key] for t in tracks]
        return 100 * sum(vals) / len(vals) if vals else None

    splits = {
        s: [t for t, b in benchmarks.items() if b["split"] == s]
        for s in {b["split"] for b in benchmarks.values()}
    }
    requests = sum(b["requests"] for b in benchmarks.values())
    answered = sum(b["answered"] for b in benchmarks.values())
    scores = {
        "index": index_of(list(benchmarks)),
        "index_by_split": {s: index_of(t) for s, t in sorted(splits.items())},
        "ll_index": index_of(list(benchmarks), "ll_skill"),
        "ll_index_by_split": {s: index_of(t, "ll_skill") for s, t in sorted(splits.items())},
        "ll_floor": LL_FLOOR,
        "simbench_score": sum(split_scores.values()) / len(split_scores) if split_scores else None,
        "simbench_score_by_split": split_scores,
        "simbench_score_pooled": sum(pooled) / len(pooled) if pooled else None,
        "requests": requests,
        "answered": answered,
        "coverage": answered / requests if requests else 0.0,
        "complete": requests == manifest["requests"]
        and not any(b["pending"] for b in benchmarks.values()),
        "benchmarks": benchmarks,
        "rows_sha256": manifest["rows_sha256"],
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out / "item-scores.parquet", compression="zstd")
        (out / "scores.json").write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    return scores
