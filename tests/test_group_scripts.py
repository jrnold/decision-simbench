"""The held-out rescaling and run-to-run variation behind the group-differences post."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
pytest.importorskip("scipy")  # scripts/alt_scores.py needs the `post` dependency group

import heldout_rescale as hr
import run_variation as rv


def surveys(seed=0, sizes=(6, 5, 4), setups=2):
    """Per survey, questions x setups x (sxy, sxx, syy, noise), from random deviations."""
    rng = np.random.default_rng(seed)
    out = []
    for n in sizes:
        y = rng.normal(size=(n, 1, 30))
        x = 0.8 * y + rng.normal(size=(n, setups, 30))
        syy = np.broadcast_to((y * y).sum(-1), (n, setups))
        out.append(np.stack([(x * y).sum(-1), (x * x).sum(-1), syy, 0.1 * syy], -1))
    return out


def brute_force(per, counts, setup):
    """Leave-one-question-out index of one setup, one survey at a time, by explicit loops."""
    out = []
    for q, c in zip(per, counts, strict=True):
        earned = true = 0.0
        for j in range(len(q)):
            others = [k for k in range(len(q)) if k != j]
            sxy = sum(c[k] * q[k, setup, 0] for k in others)
            sxx = sum(c[k] * q[k, setup, 1] for k in others)
            a = max(sxy / sxx, 0)
            earned += c[j] * (2 * a * q[j, setup, 0] - a * a * q[j, setup, 1])
            true += c[j] * (q[j, setup, 2] - q[j, setup, 3])
        out.append(100 * earned / true)
    return np.mean(out)


def test_other_questions_matches_explicit_leave_one_out_with_repeats():
    per = surveys()
    # A resample: some questions drawn twice, some not at all
    counts = [np.array([2, 0, 1, 1, 2, 0.0]), np.array([1, 1, 3, 0, 0.0]), np.ones(4)]
    fits, true_var = hr.rescaled(per, counts)
    got = hr.index(fits["other_questions"][0], true_var, pooled=False)
    assert got == pytest.approx([brute_force(per, counts, m) for m in range(2)])


def test_in_sample_is_resolution_and_beats_every_held_out_fit():
    per = surveys()
    ones = [np.ones(len(q)) for q in per]
    fits, true_var = hr.rescaled(per, ones)
    idx = {f: hr.index(e, true_var, pooled=False) for f, (e, _) in fits.items()}
    total = np.array([q.sum(0) for q in per])
    r2 = total[..., 0] ** 2 / (total[..., 1] * (total[..., 2] - total[..., 3]))
    assert idx["in_sample"] == pytest.approx(100 * r2.mean(0))
    assert all((idx["in_sample"] >= idx[f]).all() for f in hr.FITS)


def test_other_surveys_ignores_the_scored_survey():
    per = surveys()
    ones = [np.ones(len(q)) for q in per]
    before = hr.rescaled(per, ones)[0]["other_surveys"][1][0]
    per[0] = per[0] * np.array([5.0, 0.1, 1.0, 1.0])
    after = hr.rescaled(per, ones)[0]["other_surveys"][1][0]
    assert after == pytest.approx(before)


def test_factor_never_flips_the_sign():
    assert hr.slope(np.array([-1.0, 2.0])) == 0
    assert hr.slope(np.array([0.0, 0.0])) == 0


def test_removing_the_variation_recovers_the_scores_of_a_steady_model():
    rng = np.random.default_rng(1)
    rows, options, sd = 40_000, 3, 0.05
    y = rng.normal(0, 0.1, (rows, options))
    steady = 0.7 * y
    noisy = steady + rng.normal(0, sd, y.shape) - rng.normal(0, sd, y.shape)  # two requests

    def sums(x):
        return np.array([(x * y).sum(), (x * x).sum(), (y * y).sum(), 0.0, rows])

    per_row = 2 * options * sd**2  # country's plus subgroup's variance, summed over options
    assert rv.without(sums(noisy), per_row) == pytest.approx(rv.without(sums(steady), 0), rel=0.02)
    assert rv.without(sums(noisy), 0)[0] < rv.without(sums(steady), 0)[0] - 20


def test_row_variances_needs_every_run_and_the_same_request():
    a = {"r1": ({"A": 0.4, "B": 0.6}, "h"), "r2": ({"A": 1.0}, "h")}
    b = {"r1": ({"A": 0.6, "B": 0.4}, "h")}
    assert rv.row_variances([a, b], {"r1", "r2"}) == {"r1": pytest.approx(0.04)}
    with pytest.raises(ValueError, match="different requests"):
        rv.row_variances([a, {"r1": ({"A": 0.6, "B": 0.4}, "other")}], {"r1"})
