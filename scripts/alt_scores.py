"""Five alternatives to the SimBench index, each built for groups of different sizes.

For one item, `q` is the split observed from `n` respondents (counts `y = n * q`), `p` a setup's
answer over the item's `K` options, and `p~` that answer floored at `LL_FLOOR` and renormalized.
`n` comes from `simbench_di.score.group_size` (assumed for GlobalOpinionQA). An unanswered item is
scored as the uniform guess, and every benchmark (track) has equal weight, as in the index.
MoralMachineClassic (3 questions) is merged into MoralMachine as one benchmark and one dataset
(`MERGE`), so there are 24 benchmarks and 19 datasets: a 3-question benchmark's skill is a ratio
of two sums over 3 questions and too unstable to carry 1/25 of the index.

1. Noise-corrected Brier skill. `D = sum (p - q)^2 - (1 - sum q^2) / (n - 1)` is unbiased for the
   squared distance to the true split. Per benchmark, `1 - sum w D(setup) / sum w D(uniform)`,
   not floored or capped, with equal item weights (`brier`) or random-effects
   weights (`brier_re`); `brier_gain` is the unnormalized `mean D(uniform) - mean D(setup)`.
   The random-effects weight is `1 / (tau2 + v)`, the same for every setup: `v` is the sampling
   variance of `D` at the pooled setups' mean answer (delta-method term plus `2 tr(Sigma^2)`), and
   `tau2` the spread of `D` across the benchmark's items beyond it. The reference setups in
   `REFERENCE_ONLY` are left out of the mean, so adding one moves no other setup's score.
2. Information gain over the uniform guess, `IG = log K + sum q log p~`, unbiased at any `n`.
   Skill divides it by the best possible gain, `log K - H`, with `H` the Miller-Madow entropy, and
   is floored at 0 and capped at 1 per benchmark.
   Per benchmark with equal item weights (`ig`) or weights `n` (`ig_n`); `ig_nats` is the
   n-weighted gain in nats per respondent.
3. Dirichlet-multinomial predictive likelihood. Counts `y ~ DM(n, phi * p~)`, with `phi` fitted by
   maximum likelihood per setup and benchmark; the uniform guess gets its own `phi`. `dm_nats` is
   the log-likelihood ratio over the uniform guess in nats per item.
4. Calibration slope and resolution, over answered items. Regressing `q - 1/K` on `p - 1/K` without
   an intercept gives `beta` (below 1: over-confident). `r` is their correlation about `1/K`,
   corrected for sampling noise in `q` with the unbiased noise variance `q (1 - q) / (n - 1)`.
5. Pairwise posterior win rates. For each item, `DRAWS` draws of the true split from
   `Dirichlet(y + 1/2)`; the chance setup A's answer is closer to it than B's (Brier distance),
   averaged with each benchmark weighted equally, gives a win matrix and Bradley-Terry ratings.

Pooled calibration: one rescaling factor per setup for each question type the request used in the
Jev API (`QTYPES`, read from each row's `questions.q.type`), each fitted over all benchmarks with
each benchmark weighted equally, as in the index. Every request in this study is a `choice`
question, two-option ones included, so each setup gets a single slope. With `x = p - 1/K` and
`y = q - 1/K` over every question (unanswered ones count as the uniform guess, `x = 0`, as in the
index) and `T_b` the uniform guess's total noise-corrected `D` on benchmark `b`, let
`a_t = mean_b sum_{b, t}(x y) / T_b` and `c_t = mean_b sum_{b, t}(x^2) / T_b` over the questions of
type `t`. Then the index is `100 sum_t (2 a_t - c_t)`, and for each type `beta_t = a_t / c_t`,
`r_t = a_t / sqrt(c_t)`, and `spread_t = sqrt(c_t)`, so that
`index = 100 sum_t (r_t^2 - (spread_t - r_t)^2)` exactly. `brier_recal = 100 sum_t r_t^2` (a type
with `a_t <= 0` contributes 0) is the index after the best rescaling with one factor per type,
`r_all = sqrt(brier_recal / 100)` the overall resolution, and `miscal = brier_recal - brier` the
gain. `rho_t = a_t / sqrt(c_t u_t)`, with `u_t` the type's share of the uniform guess's `D`, is the
resolution within a type (a noise-corrected correlation).
The slopes are fitted to the questions they score; `brier_honest` fits them without each dataset in
turn and scores that dataset with them (`honest_calibration`), so it is the out-of-sample
counterpart.

Temperature scaling (`beta_temp_<type>`, `brier_temp`, `miscal_temp`): the logistic counterpart
of the pooled rescaling. Each answer becomes `p_k^beta / sum_j p_j^beta` (for two options,
`logit(p') = beta logit(p)`), with one `beta` per setup and API question type chosen to maximize
the equal-benchmark Brier index. The index is a sum over questions with fixed denominators, so
each type's exponent can be fitted separately; none has a closed form, so each is found
numerically (bounded search on `log beta`). Answers are first floored at
`LL_FLOOR` and renormalized, as for the log scores,
since a 0 stays 0 under any `beta`; unanswered questions stay uniform. `brier_temp` is the index
at the best `beta` and `miscal_temp = brier_temp - brier` its gain over the answers as given (it
includes the small effect of the floor). Unlike the linear rescaling it has no exact split into
resolution and spread, and it shrinks extreme answers more than moderate ones.

`brier_n` weights each question by its number of respondents, pooled over all questions:
`1 - sum n D(setup) / sum n D(uniform)`, so every respondent counts once. `brier_raw` is the
equal-benchmark Brier skill without the noise correction (plain squared distance to the observed
split). For comparison with other scoring rules on the same footing (equal benchmarks, not floored,
skill against the uniform guess): `tv` uses total variation distance to the observed split, and
`ig_raw` the information-gain skill without the floor and cap.

`brier_q` is the Brier index weighted per question: one ratio, `1 - sum D(setup) / sum D(uniform)`
over all questions, so large benchmarks count for more. For inference to other benchmarks like
these, it, the equal-benchmark index (`brier`), and the inverse-variance index (`brier_ivw`) get a
delete-one-dataset jackknife: each of the 19 datasets is left out in turn (both splits of a survey
together), the index is recomputed, and the jackknife standard error gives a t interval with 18
degrees of freedom around the full estimate (`alt-jackknife.csv`; the leave-one-out estimates are
in `alt-jackknife-loo.csv`).

Every metric also gets a question-cluster bootstrap, stratified by dataset: within each dataset,
questions are resampled with replacement, and each drawn question brings all of its rows, every
group or country it was asked of in either split. A question is its text and options within its
dataset, so a SimBenchGrouped question and the same question in SimBenchPop are one cluster. The
observed shares are kept as they are (no respondents are redrawn). The intervals are conditional on
SimBench's 19 datasets: they show how much a result would move with other questions from the same
datasets, not with other datasets (for that, see the jackknife above). The same draws give
per-benchmark intervals for the Brier skill (`brier_lo`, `brier_hi` in `alt-benchmarks.csv`) and
for each setup's paired gap to Claude Haiku 5.5 in index points (`gap_haiku`, `gap_haiku_lo`,
`gap_haiku_hi`).

`brier_ivw` weights each benchmark's Brier skill by the inverse of its sampling variance instead of
equally. The variance is the bootstrap variance of the benchmark's skill, and the weight
`1 / median_m Var(skill_mb)` takes the median over the pooled setups so that every setup gets the
same weights and differences stay paired (`ivw_weight` in `alt-benchmarks.csv`, normalized to sum to
1). The weights are held fixed in the bootstrap and the jackknife. This is a fixed-effect weighting:
it is the efficient average only if every benchmark measures the same skill, so it answers "how
well on the benchmarks SimBench measures precisely", not "how well across kinds of behavior".
In SimBench it fails: DICES, where every setup scores 0.82 to 0.96 with little sampling noise,
gets about half of the weight, so the index mostly measures DICES.

Random-effects meta-analysis (`alt-meta.csv`) treats the 19 datasets as exchangeable draws from a
population of benchmarks like SimBench's. The unit is the dataset, not the benchmark, because a
survey's two splits share questions; a dataset's value is the mean Brier skill over its benchmarks
(1 or 2), in index points, and its sampling variance is that mean's variance across the bootstrap
draws (the draws are independent across datasets, since the bootstrap is stratified by dataset).
Each setup, and each paired difference in `DIFFS` (fitted to the per-dataset differences, so its
variance includes the pairing), gets its own fit: `tau2` (the variance between datasets beyond
sampling noise) by restricted maximum likelihood, the mean `mu` with weights `1 / (tau2 + v_d)`,
a Hartung-Knapp-Sidik-Jonkman interval (`lo`, `hi`: standard error scaled by `max(1, q)` with `q`
the weighted residual variance, t with `k - 1` degrees of freedom), and a prediction interval for
one new dataset (`pi_lo`, `pi_hi`: `mu` plus or minus `t(k - 2)` times `sqrt(tau2 + se^2)`). As
`tau2` grows, the weights approach equal weights per dataset, so `mu` estimates an equal-dataset
average, not the equal-benchmark index; both are reported.

Writes `alt-scores.csv` (setup, metric, value), `alt-benchmarks.csv` (per setup and benchmark),
`alt-bootstrap.csv` (95% intervals, with paired differences), `alt-meta.csv` (random effects), and
`pairwise.csv` (win rates).

Usage: alt_scores.py <runs_dir> <rows.jsonl.gz> <out_dir>
"""

import csv
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import t as student_t

from simbench_di.score import LL_FLOOR, group_size, read_jsonl

RUNS = {
    "claude-sonnet-5-5": "batch/claude-sonnet-5-5-suite",
    "claude-haiku-5-5": "batch/claude-haiku-5-5-suite",
    "decider-v1.2": "decision/decider-v1.2",
    "decider-v1.2-share": "decision-share/decider-v1.2",
    "drex-v2.0": "decision/drex-v2.0",
    "drex-v2.0-share": "decision-share/drex-v2.0",
    "clef": "decision/clef",
    "clef-share": "decision-share/clef",
    "decider-flash-v1.2": "decision/decider-flash-v1.2",
    "decider-flash-v1.2-share": "decision-share/decider-flash-v1.2",
    "jev-1.14": "decision/jev-1.14",
    "jev-1.14-share": "decision-share/jev-1.14",
    "gpt-6-luna-decisions": "decision/gpt-6-luna-decisions",
    "gpt-6-luna-decisions-share": "decision-share/gpt-6-luna-decisions",
    # Open base models of two decision models (Decider v1.2, Drex v2.0), with SimBench's verbalized
    # prompt and reasoning off. Reference points, like the Claude runs.
    "qwen3.8-27b": "generative/qwen3.8-27b-noreason",
    "qwen3.6-35b-a3b": "generative/qwen3.6-35b-a3b-noreason",
}
# Setups scored like the others but left out of everything shared across setups: the random-effects
# and inverse-variance weights and the Bradley-Terry fit. Adding one changes no other setup's
# numbers. Each still gets a win rate, against the pooled setups only, and no rating.
REFERENCE_ONLY = {"qwen3.8-27b", "qwen3.6-35b-a3b"}


def pool():
    """Mask of the pooled setups in RUNS (callers such as individual_prompt.py replace RUNS)."""
    return np.array([k not in REFERENCE_ONLY for k in RUNS])


DIFFS = [
    ("claude-sonnet-5-5", "claude-haiku-5-5"),
    ("claude-haiku-5-5", "decider-v1.2"),
    ("decider-v1.2", "drex-v2.0-share"),
    ("jev-1.14-share", "jev-1.14"),
    ("gpt-6-luna-decisions-share", "gpt-6-luna-decisions"),
    ("decider-v1.2-share", "decider-v1.2"),
    ("decider-flash-v1.2-share", "decider-flash-v1.2"),
    ("drex-v2.0-share", "drex-v2.0"),
    ("clef-share", "clef"),
    # Each decision model against its base model.
    ("decider-v1.2", "qwen3.8-27b"),
    ("decider-v1.2-share", "qwen3.8-27b"),
    ("drex-v2.0", "qwen3.6-35b-a3b"),
    ("drex-v2.0-share", "qwen3.6-35b-a3b"),
]
DIFFS += [
    ("claude-haiku-5-5", k)
    for k in RUNS
    if not k.startswith("claude-") and ("claude-haiku-5-5", k) not in DIFFS
]
B = 1000
DRAWS = 200
MERGE = {"Pop/MoralMachineClassic": "Pop/MoralMachine"}
SEED = 20261117
HAIKU = "claude-haiku-5-5"
QTYPES = ("choice",)  # Jev API question types sent in this study; load() rejects any other


def qtype_masks(qtype):
    """Boolean mask per API question type, keyed by QTYPES."""
    return {ty: qtype == ty for ty in QTYPES}


class Items(NamedTuple):
    """Per-item arrays: observed split, group size, options, option mask, benchmark, uniform, and
    the question type sent to the API."""

    q: np.ndarray
    n: np.ndarray
    k: np.ndarray
    mask: np.ndarray
    track: np.ndarray
    uniform: np.ndarray
    qtype: np.ndarray

    def take(self, idx, q=None):
        return Items(
            self.q[idx] if q is None else q,
            self.n[idx],
            self.k[idx],
            self.mask[idx],
            self.track[idx],
            self.uniform[idx],
            self.qtype[idx],
        )


def load(runs_dir, rows_path):
    rows = list(read_jsonl(rows_path))
    keys = [list(r["scoring"]["human_distribution"]) for r in rows]
    k = np.array([len(x) for x in keys])
    width = int(k.max())
    mask = np.arange(width)[None, :] < k[:, None]
    q = np.zeros((len(rows), width))
    for i, r in enumerate(rows):
        v = np.array([r["scoring"]["human_distribution"][x] for x in keys[i]], float)
        q[i, : k[i]] = v / v.sum()
    n = np.array([group_size(r)[0] for r in rows], float)
    track = np.array([MERGE.get(t, t) for t in (r["_evaluation"]["track"] for r in rows)])
    index = {r["_evaluation"]["run_id"]: i for i, r in enumerate(rows)}
    uniform = mask / k[:, None]
    qtype = np.array([r["questions"]["q"]["type"] for r in rows])
    if unknown := set(qtype) - set(QTYPES):
        raise ValueError(f"question types {sorted(unknown)} are not in QTYPES")
    p = np.repeat(uniform[None], len(RUNS), axis=0)
    answered = np.zeros((len(RUNS), len(rows)), bool)
    for m, path in enumerate(RUNS.values()):
        latest = {}
        for rec in read_jsonl(Path(runs_dir) / path / "results.jsonl"):
            if rec["run_id"] in index:
                latest[rec["run_id"]] = rec
        for rid, rec in latest.items():
            if rec["status"] != "ok":
                continue
            i = index[rid]
            probs = rec["response"]["answers"]["q"]["probabilities"]
            v = np.array([probs[x] for x in keys[i]], float)
            p[m, i, : k[i]] = v / v.sum()
            answered[m, i] = True
    return Items(q, n, k, mask, track, uniform, qtype), p, answered


def question_clusters(rows_path):
    """Cluster id per row: a question (text and options) within its dataset, in either split."""
    ids, out = {}, []
    for r in read_jsonl(rows_path):
        q = r["questions"]["q"]
        key = (
            r["_evaluation"]["dataset"],
            q["instructions"],
            tuple(sorted(q["criteria"].items())),
        )
        out.append(ids.setdefault(key, len(ids)))
    return np.array(out)


def floored(p, mask):
    f = np.where(mask, np.maximum(p, LL_FLOOR), 0.0)
    return f / f.sum(-1, keepdims=True)


def brier_d(p, q, n):
    """Noise-corrected squared distance to the true split (unbiased)."""
    return ((p - q) ** 2).sum(-1) - (1 - (q**2).sum(-1)) / (n - 1)


def re_weights(p, q, n, track):
    """Random-effects item weights for the Brier skill, shared by every setup."""
    pbar = p[pool()].mean(0)
    e = pbar - q
    # Var of D at the mean answer: the first-order (delta-method) term, which vanishes where the
    # answer meets the observed split, plus 2 tr(Sigma^2), the variance of the noise itself.
    s2, s3 = (q**2).sum(-1), (q**3).sum(-1)
    v = 4 / n * ((q * e**2).sum(-1) - (q * e).sum(-1) ** 2) + 2 * (s2 - 2 * s3 + s2**2) / n**2
    v = np.maximum(v, 1e-8)
    d = brier_d(pbar, q, n)
    w = np.empty_like(n)
    for t in np.unique(track):
        s = track == t
        tau2 = max(float(d[s].var() - v[s].mean()), 0.0)
        w[s] = 1 / (tau2 + v[s])
    return w


def ig_parts(p, q, n, k, mask):
    """Information gain over uniform per item (setups x items), and the best possible gain."""
    logp = np.log(np.where(mask, floored(p, mask), 1.0))
    ig = np.log(k) + (q * logp).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(q > 0, q * np.log(q), 0.0).sum(-1)
    seen = (q > 0).sum(-1)
    best = np.log(k) - (h + (seen - 1) / (2 * n))
    return ig, best


def per_track(values, weights, track, tracks):
    """Weighted sums per track: values (setups x items) -> (setups x tracks)."""
    return np.stack([(values[..., track == t] * weights[track == t]).sum(-1) for t in tracks], -1)


def pooled(d_m, d_u, w):
    """Brier index pooled over all questions with question weights w."""
    return 100 * (1 - (d_m * w).sum(-1) / (d_u * w).sum())


def point_scores(it, p, w_re):
    q, n, k, mask, track, uniform, qtype = it
    tracks = np.unique(track)
    ones = np.ones_like(n)
    d_m, d_u = brier_d(p, q, n), brier_d(uniform, q, n)
    ig, best = ig_parts(p, q, n, k, mask)
    count = per_track(ones, ones, track, tracks)
    out = {}
    # The Brier skill is not floored or capped: a benchmark where a setup is further from the truth
    # than the uniform guess counts as negative. The information-gain skill keeps the index's floor.
    for name, w in (("brier", ones), ("brier_re", w_re)):
        out[name] = 1 - per_track(d_m, w, track, tracks) / per_track(d_u, w, track, tracks)
    raw_m, raw_u = ((p - q) ** 2).sum(-1), ((uniform - q) ** 2).sum(-1)
    raw = per_track(raw_m, ones, track, tracks) / per_track(raw_u, ones, track, tracks)
    out["brier_raw"] = 1 - raw
    tv_m, tv_u = 0.5 * np.abs(p - q).sum(-1), 0.5 * np.abs(uniform - q).sum(-1)
    out["tv"] = 1 - per_track(tv_m, ones, track, tracks) / per_track(tv_u, ones, track, tracks)
    out["brier_gain"] = per_track(d_u - d_m, ones, track, tracks) / count
    out["ig"] = np.clip(
        per_track(ig, ones, track, tracks) / per_track(best, ones, track, tracks), 0, 1
    )
    out["ig_raw"] = per_track(ig, ones, track, tracks) / per_track(best, ones, track, tracks)
    out["ig_n"] = np.clip(per_track(ig, n, track, tracks) / per_track(best, n, track, tracks), 0, 1)
    out["ig_nats"] = per_track(ig, n, track, tracks) / per_track(ones, n, track, tracks)
    # Pooled calibration: per-benchmark sums scaled by the uniform guess's total D (see docstring)
    t_u = per_track(d_u, ones, track, tracks)
    x, yv = p - uniform, q - uniform
    out["cal_a"] = per_track((x * yv).sum(-1), ones, track, tracks) / t_u
    out["cal_c"] = per_track((x * x).sum(-1), ones, track, tracks) / t_u
    for ty, sel in qtype_masks(qtype).items():
        w_t = sel.astype(float)
        out[f"cal_a_{ty}"] = per_track((x * yv).sum(-1), w_t, track, tracks) / t_u
        out[f"cal_c_{ty}"] = per_track((x * x).sum(-1), w_t, track, tracks) / t_u
        out[f"cal_u_{ty}"] = per_track(d_u, w_t, track, tracks) / t_u
    return tracks, out


def pooled_calibration(out):
    """Per-type slopes and resolution, the recalibrated index, and its gain, per setup."""
    a_all, c_all = out["cal_a"].mean(-1), out["cal_c"].mean(-1)
    res, recal = {}, 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        for ty in QTYPES:
            a, c = out[f"cal_a_{ty}"].mean(-1), out[f"cal_c_{ty}"].mean(-1)
            u = out[f"cal_u_{ty}"].mean(-1)
            r = np.where(c > 0, a / np.sqrt(c), 0.0)
            res[f"beta_{ty}"] = np.where(c > 0, a / c, np.nan)
            res[f"r_{ty}"] = r
            res[f"rho_{ty}"] = np.where((c > 0) & (u > 0), a / np.sqrt(c * u), np.nan)
            res[f"spread_{ty}"] = np.sqrt(c)
            recal = recal + 100 * np.where(a > 0, r**2, 0.0)
        res["r_all"] = np.sqrt(recal / 100)
        res["brier_recal"] = recal
        res["miscal"] = recal - 100 * (2 * a_all - c_all)
    return res


def honest_calibration(out, tracks):
    """Out-of-sample ("honest") rescaled index: each slope fitted without the dataset it scores.

    For every dataset (both splits of a survey together, as in the jackknife) and question type
    `t`, the slope is `beta_t = max(0, mean_b a_bt / mean_b c_bt)` over the other datasets'
    benchmarks, and each held-out benchmark's skill after rescaling its answers by those slopes is
    `sum_t (2 beta_t a_bt - beta_t^2 c_bt)` (exact, from the same per-benchmark sums as the pooled
    fit). `brier_honest` averages those skills over all benchmarks, and
    `miscal_honest = brier_honest - brier` is the gain, which can be negative when a slope fitted
    elsewhere misfits a dataset.
    """
    dataset = np.array([str(t).split("/")[1] for t in tracks])
    skill = np.zeros_like(out["cal_a"])  # setups x tracks
    for ty in QTYPES:
        a, c = out[f"cal_a_{ty}"], out[f"cal_c_{ty}"]
        for d in np.unique(dataset):
            held, rest = dataset == d, dataset != d
            ca = c[:, rest].mean(-1)
            beta = np.where(
                ca > 0, np.maximum(a[:, rest].mean(-1), 0) / np.where(ca > 0, ca, 1), 0.0
            )
            skill[:, held] += 2 * beta[:, None] * a[:, held] - beta[:, None] ** 2 * c[:, held]
    honest = 100 * skill.mean(-1)
    given = 100 * (2 * out["cal_a"] - out["cal_c"]).mean(-1)
    return {"brier_honest": honest, "miscal_honest": honest - given}


CAL_METRICS = (
    *(f"{m}_{ty}" for ty in QTYPES for m in ("beta", "r", "rho", "spread")),
    "r_all",
    "brier_recal",
    "miscal",
)
HONEST_METRICS = ("brier_honest", "miscal_honest")
TEMP_METRICS = (*(f"beta_temp_{ty}" for ty in QTYPES), "brier_temp", "miscal_temp")
UNIT_METRICS = {
    m for m in (*CAL_METRICS, *TEMP_METRICS) if m.split("_")[0] in ("beta", "r", "rho", "spread")
}
TEMP_BOUNDS = (np.log(0.02), np.log(20.0))


def tempered(pf, mask, beta):
    """Answers raised to the power beta (scalar or per question) and renormalized."""
    beta = np.asarray(beta, float)
    t = np.where(mask, pf ** (beta[:, None] if beta.ndim else beta), 0.0)
    return t / t.sum(-1, keepdims=True)


def temperature(it, p, brier):
    """Best temperature per setup and the equal-benchmark Brier index it reaches.

    `brier` is the index as given (setups), so `miscal_temp` is the gain from tempering.
    """
    q, n, _, mask, track, uniform, qtype = it
    _, tidx = np.unique(track, return_inverse=True)
    nb = tidx.max() + 1
    noise = (1 - (q**2).sum(-1)) / (n - 1)
    t_u = np.bincount(tidx, brier_d(uniform, q, n), nb)
    types = qtype_masks(qtype)

    def index(pf, beta):
        d = ((tempered(pf, mask, beta) - q) ** 2).sum(-1) - noise
        return 100 * (1 - np.bincount(tidx, d, nb) / t_u).mean()

    out = {mt: np.zeros(p.shape[0]) for mt in TEMP_METRICS}
    for m in range(p.shape[0]):
        pf = floored(p[m], mask)
        beta = np.ones(len(n))
        for ty, sel in types.items():  # separable: each type's questions only move its own terms

            def loss(lb, pf=pf, sel=sel, beta=beta):
                return -index(pf, np.where(sel, np.exp(lb), beta))

            res = minimize_scalar(loss, bounds=TEMP_BOUNDS, method="bounded")
            out[f"beta_temp_{ty}"][m] = float(np.exp(res.x))
            beta = np.where(sel, np.exp(res.x), beta)
        out["brier_temp"][m] = index(pf, beta)
    out["miscal_temp"] = out["brier_temp"] - brier
    return out


def dm_loglik(log_phi, p, y, n, mask):
    phi = np.exp(log_phi)
    a = np.where(mask, phi * p, 1.0)
    terms = np.where(mask, gammaln(y + a) - gammaln(a), 0.0)
    return float((gammaln(phi) - gammaln(n + phi) + terms.sum(-1)).sum())


def dm_fit(p, y, n, mask):
    res = minimize_scalar(
        lambda lp: -dm_loglik(lp, p, y, n, mask),
        bounds=(np.log(0.1), np.log(1e6)),
        method="bounded",
    )
    return -res.fun, float(np.exp(res.x))


def calibration(p, it):
    q, n, k, mask = it.q, it.n, it.k, it.mask
    x = np.where(mask, p - 1 / k[:, None], 0.0)
    yv = np.where(mask, q - 1 / k[:, None], 0.0)
    noise = np.where(mask, q * (1 - q) / (n[:, None] - 1), 0.0)
    sxy, sxx, syy = (x * yv).sum(), (x * x).sum(), (yv * yv).sum() - noise.sum()
    beta = sxy / sxx if sxx > 0 else np.nan
    r = sxy / np.sqrt(sxx * syy) if sxx > 0 and syy > 0 else np.nan
    return beta, r


def pairwise(it, p, rng):
    """Win matrix W[a, b]: benchmark-weighted chance that a is closer to the true split than b."""
    q, n, mask, track = it.q, it.n, it.mask, it.track
    m = p.shape[0]
    wins = np.zeros((m, m))
    y = n[:, None] * q
    for t in np.unique(track):
        idx = np.flatnonzero(track == t)
        for chunk in np.array_split(idx, max(1, len(idx) // 250)):
            shape = np.where(mask[chunk], y[chunk] + 0.5, 0.0)
            g = rng.gamma(
                np.where(shape > 0, shape, 1.0)[:, None, :], size=(len(chunk), DRAWS, q.shape[1])
            )
            g = np.where(shape[:, None, :] > 0, g, 0.0)
            draws = g / g.sum(-1, keepdims=True)
            loss = ((p[:, chunk, None, :] - draws[None]) ** 2).sum(-1)  # setups x items x draws
            less = (loss[:, None] < loss[None, :]).mean(-1) + 0.5 * (
                loss[:, None] == loss[None, :]
            ).mean(-1)
            wins += less.sum(-1) / len(idx)
    np.fill_diagonal(wins, 0.0)
    return wins


def bradley_terry(wins, iters=2000):
    m = wins.shape[0]
    games = wins + wins.T
    s = np.ones(m)
    for _ in range(iters):
        denom = (games / (s[:, None] + s[None, :])).sum(1)
        s = wins.sum(1) / denom
        s = s / np.exp(np.log(s).mean())
    return np.log(s)


def bootstrap(it, p, w_re, cluster, rng):
    """Question-cluster bootstrap, stratified by dataset (see the module docstring)."""
    names = list(RUNS)
    n, track = it.n, it.track
    tracks = np.unique(track)
    dataset = np.array([str(t).split("/")[1] for t in track])
    strata = []  # per dataset: the row indices of each of its question clusters
    for d in np.unique(dataset):
        rows_d = np.flatnonzero(dataset == d)
        cl = cluster[rows_d]
        strata.append([rows_d[cl == c] for c in np.unique(cl)])
    metrics = ("brier", "brier_re", "brier_gain", "ig", "ig_nats", "brier_raw", "tv", "ig_raw")
    pooled_metrics = ("brier_q", "brier_n", *CAL_METRICS, *HONEST_METRICS, *TEMP_METRICS)
    draws = {mt: [] for mt in metrics + pooled_metrics}
    per_bench = []  # B x setups x tracks, Brier skill
    for _ in range(B):
        idx = np.concatenate(
            [members[i] for members in strata for i in rng.integers(0, len(members), len(members))]
        )
        if len(np.unique(track[idx])) != len(tracks):
            raise RuntimeError("a bootstrap draw left out a whole benchmark")
        sub = it.take(idx)
        _, out = point_scores(sub, p[:, idx], w_re[idx])
        for mt in metrics:
            draws[mt].append((1 if mt == "ig_nats" else 100) * out[mt].mean(-1))
        d_m, d_u = brier_d(p[:, idx], sub.q, n[idx]), brier_d(sub.uniform, sub.q, n[idx])
        draws["brier_q"].append(pooled(d_m, d_u, np.ones_like(n[idx])))
        draws["brier_n"].append(pooled(d_m, d_u, n[idx]))
        for mt, v in pooled_calibration(out).items():
            draws[mt].append(v)
        for mt, v in honest_calibration(out, tracks).items():
            draws[mt].append(v)
        for mt, v in temperature(sub, p[:, idx], 100 * out["brier"].mean(-1)).items():
            draws[mt].append(v)
        per_bench.append(out["brier"])
    per_bench = np.array(per_bench)  # B x setups x tracks
    w_ivw = 1 / np.median(per_bench.var(0)[pool()], axis=0)  # tracks, shared by every setup
    w_ivw = w_ivw / w_ivw.sum()
    draws["brier_ivw"] = list(100 * (per_bench * w_ivw).sum(-1))
    pooled_metrics = (*pooled_metrics, "brier_ivw")
    rows = []
    for mt in metrics + pooled_metrics:
        a = np.array(draws[mt])  # B x setups
        cols = [(nm, a[:, i]) for i, nm in enumerate(names)]
        cols += [(f"{x} - {y}", a[:, names.index(x)] - a[:, names.index(y)]) for x, y in DIFFS]
        for nm, v in cols:
            lo, hi = np.percentile(v, [2.5, 97.5])
            digits = 3 if mt in UNIT_METRICS else 2
            rows.append(
                {"metric": mt, "comparison": nm, "lo": round(lo, digits), "hi": round(hi, digits)}
            )
    lo, hi = np.percentile(per_bench, [2.5, 97.5], axis=0)  # setups x tracks
    gap = per_bench[:, names.index(HAIKU)][:, None, :] - per_bench  # Haiku minus each setup
    gap_lo, gap_hi = np.percentile(100 * gap, [2.5, 97.5], axis=0)
    return rows, lo, hi, gap_lo, gap_hi, w_ivw, per_bench


def reml_meta(y, v):
    """Random-effects meta-analysis of estimates y with sampling variances v (see docstring)."""
    k = len(y)

    def neg_loglik(t2):
        w = 1 / (v + t2)
        mu = (w * y).sum() / w.sum()
        return 0.5 * (np.log(v + t2).sum() + np.log(w.sum()) + (w * (y - mu) ** 2).sum())

    upper = max(10 * float(y.var()), 1e-8)
    res = minimize_scalar(neg_loglik, bounds=(0.0, upper), method="bounded")
    t2 = 0.0 if neg_loglik(0.0) <= res.fun else float(res.x)
    w = 1 / (v + t2)
    mu = float((w * y).sum() / w.sum())
    q = float((w * (y - mu) ** 2).sum() / (k - 1))
    se = float(np.sqrt(max(1.0, q) / w.sum()))
    ci, pi = student_t.ppf(0.975, k - 1) * se, student_t.ppf(0.975, k - 2) * np.sqrt(t2 + se**2)
    return {
        "k": k,
        "mu": mu,
        "se": se,
        "lo": mu - ci,
        "hi": mu + ci,
        "tau": float(np.sqrt(t2)),
        "pi_lo": mu - pi,
        "pi_hi": mu + pi,
    }


def meta(tracks, skill, per_bench):
    """Random effects over datasets for every setup and every difference in DIFFS."""
    names = list(RUNS)
    dataset_of_track = np.array([str(t).split("/")[1] for t in tracks])
    datasets = sorted(set(dataset_of_track))
    avg = np.stack([dataset_of_track == d for d in datasets], 1) / np.array(
        [(dataset_of_track == d).sum() for d in datasets]
    )  # tracks x datasets: mean over a dataset's benchmarks
    obs, draws = 100 * skill @ avg, 100 * per_bench @ avg  # setups x G, B x setups x G
    cols = [(nm, obs[i], draws[:, i]) for i, nm in enumerate(names)]
    cols += [
        (
            f"{x} - {y}",
            obs[names.index(x)] - obs[names.index(y)],
            draws[:, names.index(x)] - draws[:, names.index(y)],
        )
        for x, y in DIFFS
    ]
    rows = []
    for nm, y, d in cols:
        fit = reml_meta(y, d.var(0, ddof=1))
        rows.append(
            {"comparison": nm} | {k: v if k == "k" else round(v, 2) for k, v in fit.items()}
        )
    return rows


def jackknife(it, p, tracks, skill, w_ivw):
    """Delete-one-dataset jackknife of the Brier index under both weightings.

    `skill` is the per-benchmark Brier skill (setups x tracks). Leaving out dataset g drops its
    benchmarks (both splits): the equal-benchmark index averages the remaining skills, and the
    per-question index pools `D` over the remaining questions. The standard error is
    `sqrt((G - 1) / G * sum (theta_-g - mean)^2)`, and the interval is the full estimate plus or
    minus `t(0.975, G - 1)` standard errors. Differences between setups are jackknifed directly,
    so they are paired.
    """
    names = list(RUNS)
    d_m, d_u = brier_d(p, it.q, it.n), brier_d(it.uniform, it.q, it.n)
    dataset_of_track = np.array([str(t).split("/")[1] for t in tracks])
    item_dataset = np.array([str(t).split("/")[1] for t in it.track])
    datasets = sorted(set(dataset_of_track))
    g = len(datasets)

    def index_eq(keep_tracks):
        return 100 * skill[:, keep_tracks].mean(1)

    def index_q(keep_items):
        return 100 * (1 - d_m[:, keep_items].sum(1) / d_u[keep_items].sum())

    def index_ivw(keep_tracks):
        w = w_ivw[keep_tracks]
        return 100 * (skill[:, keep_tracks] * w).sum(1) / w.sum()

    every_track, every_item = np.ones(len(tracks), bool), np.ones(len(it.track), bool)
    full = {
        "brier": index_eq(every_track),
        "brier_q": index_q(every_item),
        "brier_ivw": index_ivw(every_track),
    }
    loo = {
        "brier": np.array([index_eq(dataset_of_track != d) for d in datasets]),
        "brier_q": np.array([index_q(item_dataset != d) for d in datasets]),
        "brier_ivw": np.array([index_ivw(dataset_of_track != d) for d in datasets]),
    }  # G x setups
    tcrit = float(student_t.ppf(0.975, g - 1))
    rows, loo_rows = [], []
    for mt in ("brier", "brier_q", "brier_ivw"):
        cols = [(nm, full[mt][i], loo[mt][:, i]) for i, nm in enumerate(names)]
        cols += [
            (
                f"{x} - {y}",
                full[mt][names.index(x)] - full[mt][names.index(y)],
                loo[mt][:, names.index(x)] - loo[mt][:, names.index(y)],
            )
            for x, y in DIFFS
        ]
        for nm, est, v in cols:
            se = float(np.sqrt((g - 1) / g * ((v - v.mean()) ** 2).sum()))
            rows.append(
                {
                    "metric": mt,
                    "comparison": nm,
                    "estimate": round(float(est), 2),
                    "se": round(se, 2),
                    "lo": round(float(est) - tcrit * se, 2),
                    "hi": round(float(est) + tcrit * se, 2),
                }
            )
        loo_rows += [
            {"metric": mt, "setup": nm, "left_out": d, "estimate": round(float(loo[mt][k, i]), 2)}
            for i, nm in enumerate(names)
            for k, d in enumerate(datasets)
        ]
    return rows, loo_rows


def annotate(per_bench, tracks, skill, w_ivw, intervals):
    """Add the inverse-variance weight, skill interval, and gap to Haiku to per-benchmark rows."""
    b_lo, b_hi, g_lo, g_hi = intervals
    setup_pos = {nm: m for m, nm in enumerate(RUNS)}
    track_pos = {str(t): j for j, t in enumerate(tracks)}
    h = setup_pos[HAIKU]
    for rec in per_bench:
        m, j = setup_pos[str(rec["setup"])], track_pos[str(rec["track"])]
        rec["ivw_weight"] = round(float(w_ivw[j]), 5)
        rec["brier_lo"], rec["brier_hi"] = round(float(b_lo[m, j]), 4), round(float(b_hi[m, j]), 4)
        rec["gap_haiku"] = round(100 * float(skill[h, j] - skill[m, j]), 2)
        rec["gap_haiku_lo"], rec["gap_haiku_hi"] = (
            round(float(g_lo[m, j]), 2),
            round(float(g_hi[m, j]), 2),
        )


def main(runs_dir, rows_path, out_dir):
    rng = np.random.default_rng(SEED)
    it, p, answered = load(runs_dir, rows_path)
    q, n, _, mask, track, uniform, _ = it
    names = list(RUNS)
    w_re = re_weights(p, q, n, track)
    tracks, out = point_scores(it, p, w_re)

    y = n[:, None] * q
    dm = np.zeros((len(names), len(tracks)))
    phi = np.zeros_like(dm)
    beta = np.full_like(dm, np.nan)
    r = np.full_like(dm, np.nan)
    for j, t in enumerate(tracks):
        s = track == t
        ll_u, _ = dm_fit(uniform[s], y[s], n[s], mask[s])
        for m in range(len(names)):
            ll_m, phi[m, j] = dm_fit(floored(p[m, s], mask[s]), y[s], n[s], mask[s])
            dm[m, j] = (ll_m - ll_u) / s.sum()
            a = s & answered[m]
            if a.any():
                beta[m, j], r[m, j] = calibration(p[m, a], it.take(a))
    out["dm_nats"] = dm

    wins = pairwise(it, p, rng)
    games = wins + wins.T
    # Ratings and win rates against the pooled setups only (REFERENCE_ONLY).
    pooled_setups = pool()
    rating = np.full(len(names), np.nan)
    rating[pooled_setups] = bradley_terry(wins[np.ix_(pooled_setups, pooled_setups)])
    win_rate = wins[:, pooled_setups].sum(1) / games[:, pooled_setups].sum(1)

    d_all, d_uni = brier_d(p, q, n), brier_d(uniform, q, n)
    cal = pooled_calibration(out)
    honest = honest_calibration(out, tracks)
    temp = temperature(it, p, 100 * out["brier"].mean(-1))
    split = sum(
        100 * (cal[f"r_{ty}"] ** 2 - (cal[f"spread_{ty}"] - cal[f"r_{ty}"]) ** 2) for ty in QTYPES
    )
    if not np.allclose(100 * out["brier"].mean(-1), split):
        raise RuntimeError("per-type calibration does not decompose the Brier index")
    summary = []
    for m, nm in enumerate(names):
        vals = {
            mt: 100 * out[mt][m].mean()
            for mt in ("brier", "brier_re", "brier_gain", "ig", "ig_n", "brier_raw", "tv", "ig_raw")
        }
        vals |= {
            "brier_q": 100 * (1 - d_all[m].sum() / d_uni.sum()),
            "brier_n": pooled(d_all[m], d_uni, n),
            "ig_nats": out["ig_nats"][m].mean(),
            "dm_nats": dm[m].mean(),
            "beta": np.nanmedian(beta[m]),
            "r": np.nanmedian(r[m]),
            **{mt: cal[mt][m] for mt in CAL_METRICS},
            **{mt: honest[mt][m] for mt in HONEST_METRICS},
            **{mt: temp[mt][m] for mt in TEMP_METRICS},
            "bt_rating": rating[m],
            "win_rate": win_rate[m],
        }
        summary += [
            {"setup": nm, "metric": mt, "value": round(float(v), 4)}
            for mt, v in vals.items()
            if not (mt == "bt_rating" and np.isnan(v))
        ]
    per_bench = [
        {
            "setup": nm,
            "track": t,
            "brier": round(float(out["brier"][m, j]), 4),
            "brier_re": round(float(out["brier_re"][m, j]), 4),
            "brier_gain": round(float(out["brier_gain"][m, j]), 4),
            "ig": round(float(out["ig"][m, j]), 4),
            "ig_nats": round(float(out["ig_nats"][m, j]), 4),
            "dm_nats": round(float(dm[m, j]), 4),
            "phi": round(float(phi[m, j]), 1),
            "beta": round(float(beta[m, j]), 3),
            "r": round(float(r[m, j]), 3),
        }
        for m, nm in enumerate(names)
        for j, t in enumerate(tracks)
    ]
    pairs = [
        {"setup": a, "opponent": b, "win_rate": round(float(wins[i, j] / games[i, j]), 4)}
        for i, a in enumerate(names)
        for j, b in enumerate(names)
        if i != j
    ]
    boot, b_lo, b_hi, g_lo, g_hi, w_ivw, draws = bootstrap(
        it, p, w_re, question_clusters(rows_path), rng
    )
    jack, jack_loo = jackknife(it, p, tracks, out["brier"], w_ivw)
    meta_rows = meta(tracks, out["brier"], draws)
    ivw = 100 * (out["brier"] * w_ivw).sum(-1)
    summary += [
        {"setup": nm, "metric": "brier_ivw", "value": round(float(ivw[m]), 4)}
        for m, nm in enumerate(names)
    ]
    annotate(per_bench, tracks, out["brier"], w_ivw, (b_lo, b_hi, g_lo, g_hi))

    outp = Path(out_dir)
    for name, recs in (
        ("alt-scores.csv", summary),
        ("alt-benchmarks.csv", per_bench),
        ("alt-bootstrap.csv", boot),
        ("alt-jackknife.csv", jack),
        ("alt-jackknife-loo.csv", jack_loo),
        ("alt-meta.csv", meta_rows),
        ("pairwise.csv", pairs),
    ):
        with (outp / name).open("w", newline="") as f:
            wr = csv.DictWriter(f, list(recs[0]))
            wr.writeheader()
            wr.writerows(recs)


if __name__ == "__main__":
    main(*sys.argv[1:])
