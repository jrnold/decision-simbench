import json
import math

import pytest

from simbench_di.build import build, dumps
from simbench_di.score import group_size, item_table, read_jsonl, score


def result(row, probs: dict[str, float] | None = None, status="ok", ms=5.0):
    r = {"run_id": row["_evaluation"]["run_id"], "status": status, "model_request_wall_ms": ms}
    if status == "ok" and probs is not None:
        choice = max(probs, key=lambda k: probs[k])
        r["response"] = {
            "model": "t",
            "answers": {"q": {"type": "choice", "choice": choice, "probabilities": probs}},
        }
    else:
        r["error"] = "x"
    return r


@pytest.fixture
def suite(raw, tmp_path):
    out = tmp_path / "suite"
    build(raw, out)
    return out, list(read_jsonl(out / "rows.jsonl.gz"))


def write(path, results):
    path.write_text("".join(dumps(r) + "\n" for r in results))
    return path


def run_score(suite, tmp_path, results):
    out, _ = suite
    return score(
        out / "rows.jsonl.gz",
        write(tmp_path / "results.jsonl", results),
        out / "manifest.json",
        tmp_path / "scores",
    )


def test_uniform_guess_scores_zero_and_oracle_scores_100(suite, tmp_path):
    _, rows = suite
    uniform = [
        result(
            r,
            {k: 1 / len(r["questions"]["q"]["criteria"]) for k in r["questions"]["q"]["criteria"]},
        )
        for r in rows
    ]
    s = run_score(suite, tmp_path, uniform)
    assert s["index"] == pytest.approx(0, abs=1e-9) and s["simbench_score"] == pytest.approx(
        0, abs=1e-9
    )
    oracle = [result(r, dict(r["scoring"]["human_distribution"])) for r in rows]
    s = run_score(suite, tmp_path, oracle)
    assert (
        s["index"] == pytest.approx(100)
        and s["simbench_score"] == pytest.approx(100)
        and s["complete"]
    )


def test_unanswered_requests_count_as_wrong(suite, tmp_path):
    _, rows = suite
    oracle = [result(r, dict(r["scoring"]["human_distribution"])) for r in rows]
    oracle[0] = result(rows[0], status="unsupported")
    s = run_score(suite, tmp_path, oracle)
    toy = s["benchmarks"]["Pop/Toy"]
    assert toy["coverage"] == 0.5 and toy["unsupported"] == 1 and toy["skill"] == pytest.approx(0.5)
    assert s["index"] < 100


def test_worse_than_uniform_is_floored_per_benchmark_but_not_in_simbench_score(suite, tmp_path):
    _, rows = suite
    bad = []
    for r in rows:
        gold = r["scoring"]["human_distribution"]
        worst = min(gold, key=gold.get)
        bad.append(result(r, {k: 1.0 if k == worst else 0.0 for k in gold}))
    s = run_score(suite, tmp_path, bad)
    assert s["index"] == 0 and s["simbench_score"] < 0


def test_resumed_run_uses_the_last_result_per_request(suite, tmp_path):
    _, rows = suite
    oracle = [result(r, dict(r["scoring"]["human_distribution"])) for r in rows]
    s = run_score(suite, tmp_path, [result(rows[0], status="error"), *oracle])
    assert s["complete"] and s["index"] == pytest.approx(100)


def test_partial_run_is_incomplete_and_writes_outputs(suite, tmp_path):
    _, rows = suite
    s = run_score(
        suite, tmp_path, [result(rows[0], dict(rows[0]["scoring"]["human_distribution"]))]
    )
    assert not s["complete"] and 0 < s["coverage"] < 1
    assert (tmp_path / "scores" / "item-scores.parquet").exists()
    assert json.loads((tmp_path / "scores" / "scores.json").read_text())["requests"] == 5


def test_headline_is_the_mean_of_split_scores_not_the_pooled_mean(suite, tmp_path):
    _, rows = suite
    results = []
    for r in rows:
        gold = r["scoring"]["human_distribution"]
        if r["split"] == "SimBenchPop":
            results.append(result(r, dict(gold)))
        else:
            results.append(result(r, {k: 1 / len(gold) for k in gold}))
    s = run_score(suite, tmp_path, results)
    assert s["simbench_score_by_split"] == {
        "SimBenchGrouped": pytest.approx(0, abs=1e-9),
        "SimBenchPop": pytest.approx(100),
    }
    assert s["simbench_score"] == pytest.approx(50)
    assert s["simbench_score_pooled"] != pytest.approx(50)  # 3 Pop rows against 2 Grouped rows


def test_uniform_scores_zero_on_a_subset_of_the_suite(suite, tmp_path):
    out, rows = suite
    subset = [
        rows[0],
        rows[2],
        rows[3],
    ]  # Toy loses a row, so its baseline differs from the manifest's
    rows_path = tmp_path / "subset.jsonl"
    rows_path.write_text("".join(dumps(r) + "\n" for r in subset))
    uniform = [
        result(
            r,
            {k: 1 / len(r["questions"]["q"]["criteria"]) for k in r["questions"]["q"]["criteria"]},
        )
        for r in subset
    ]
    s = score(rows_path, write(tmp_path / "results.jsonl", uniform), out / "manifest.json")
    assert s["index"] == pytest.approx(0, abs=1e-9)
    assert s["simbench_score"] == pytest.approx(0, abs=1e-9)
    assert s["simbench_score_pooled"] == pytest.approx(0, abs=1e-9)


def test_log_likelihood_index_is_0_for_uniform_and_100_for_the_observed_split(suite, tmp_path):
    _, rows = suite
    uniform = [
        result(
            r,
            {k: 1 / len(r["questions"]["q"]["criteria"]) for k in r["questions"]["q"]["criteria"]},
        )
        for r in rows
    ]
    oracle = [result(r, dict(r["scoring"]["human_distribution"])) for r in rows]
    assert run_score(suite, tmp_path, uniform)["ll_index"] == pytest.approx(0, abs=1e-9)
    assert run_score(suite, tmp_path, oracle)["ll_index"] == pytest.approx(100)


def test_log_likelihood_floors_a_zero_probability(suite, tmp_path):
    _, rows = suite
    sure = []
    for r in rows:
        keys = list(r["scoring"]["human_distribution"])
        sure.append(result(r, {k: float(i == 0) for i, k in enumerate(keys)}))
    s = run_score(suite, tmp_path, sure)
    toy = s["benchmarks"]["Pop/Toy"]
    assert math.isfinite(toy["mean_kl"]) and toy["ll_sim"] < 0 and toy["ll_skill"] == 0


def test_log_likelihood_weights_requests_by_group_size():
    def row(i, n, aux=None):
        return {
            "_evaluation": {"run_id": f"r{i}", "track": "Pop/T", "dataset": "T"},
            "split": "SimBenchPop",
            "scoring": {
                "human_distribution": {"A": 0.5, "B": 0.5},
                "tv_uniform": 0.0,
                "modal": ["A"],
            },
            "metadata": {"group_size": n, "auxiliary": aux},
        }

    rows = [row(0, 300), row(1, -1, '{"country": "Egypt", "source": "WVS"}')]
    items = item_table(
        rows, [result(rows[0], {"A": 0.9, "B": 0.1}), result(rows[1], {"A": 0.5, "B": 0.5})]
    )
    assert items[0]["n"] == 300 and items[1]["n"] == 1200
    assert items[0]["kl"] > 0 and items[1]["kl"] == pytest.approx(0)


def test_group_size_falls_back_to_the_survey_minimum():
    def meta(n, aux):
        return {"metadata": {"group_size": n, "auxiliary": aux}}

    assert group_size(meta(16, None)) == (16, False)
    assert group_size(meta(-1, '{"source": "GAS"}')) == (1000, True)
    assert group_size(meta(-1, {"source": "WVS"})) == (1200, True)
    with pytest.raises(ValueError, match="no assumed size"):
        group_size(meta(-1, None))
