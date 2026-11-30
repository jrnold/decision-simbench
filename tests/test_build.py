import json

import pytest

from simbench_di.build import build, convert_row, parse_options, persona
from simbench_di.score import read_jsonl


def test_parse_options_keeps_multiline_options(moral):
    stem, opts = parse_options(moral, ["A", "B"])
    assert stem == "You will be presented with a dilemma."
    assert (
        opts["A"].startswith("Stay, outcome")
        and "1 woman" in opts["A"]
        and "Swerve" not in opts["A"]
    )
    assert opts["B"].endswith("1 boy")


def test_parse_options_rejects_missing_or_misordered_options():
    with pytest.raises(ValueError):
        parse_options("Question?\n\nOptions:\n(A): x\n(C): y", ["A", "B"])
    with pytest.raises(ValueError):
        parse_options("No options here", ["A", "B"])


def test_persona_fills_variables_and_rejects_leftovers():
    assert persona("From {country}.", {"country": "Peru"}).endswith("\nFrom Peru.")
    with pytest.raises(ValueError):
        persona("From {country}.", {})


def test_convert_row_gold_is_normalized_and_hidden_from_payload():
    rec = {
        "Unnamed: 0": "7",
        "group_prompt_template": "T",
        "group_prompt_variable_map": "{}",
        "input_template": "Q?\n\nOptions:\n(A): x\n(B): y",
        "auxiliary": "{}",
        "group_size": "10",
        "human_answer": "{'A': 30.0, 'B': 30.0}",
        "dataset_name": "Toy",
    }
    row = convert_row("Pop", rec)
    assert row["id"] == "simbench-pop-00007"
    assert row["scoring"]["human_distribution"] == {"A": 0.5, "B": 0.5}
    assert row["scoring"]["modal"] == ["A", "B"]
    assert row["scoring"]["tv_uniform"] == 0
    payload = json.dumps({"state": row["state"], "questions": row["questions"]})
    assert "human_distribution" not in payload and "0.5" not in payload
    assert list(row["questions"]["q"]) == ["type", "instructions", "criteria"] or set(
        row["questions"]["q"]
    ) == {"type", "instructions", "criteria"}


def test_build_is_deterministic_and_matches_kit_row_shape(raw, tmp_path):
    a = build(raw, tmp_path / "a")
    b = build(raw, tmp_path / "b")
    assert a["rows_sha256"] == b["rows_sha256"]
    assert a["requests"] == 5 and a["excluded"] == 0
    rows = list(read_jsonl(tmp_path / "a" / "rows.jsonl.gz"))
    assert [r["id"] for r in rows] == [
        "simbench-pop-00000",
        "simbench-pop-00001",
        "simbench-pop-00002",
        "simbench-grouped-00000",
        "simbench-grouped-00001",
    ]
    for r in rows:
        q = r["questions"]["q"]
        assert q["type"] == "choice" and 2 <= len(q["criteria"]) <= 255
        assert {"run_id", "dataset", "group_id", "track", "payload_sha256", "catalog_id"} <= set(
            r["_evaluation"]
        )
    assert a["benchmarks"]["Pop/Toy"]["requests"] == 2
    assert a["dataset_tv_uniform"]["Toy"] > 0


def test_build_excludes_with_reason_not_silently(raw, tmp_path):
    text = (raw / "SimBenchPop.csv").read_text().replace("(B): No", "(Z): No", 1)
    (raw / "SimBenchPop.csv").write_text(text)
    m = build(raw, tmp_path / "out")
    assert m["excluded"] == 1 and m["requests"] == 4
    excluded = json.loads((tmp_path / "out" / "excluded-questions.json").read_text())
    assert excluded[0]["id"] == "simbench-pop-00000" and "option" in excluded[0]["reason"]


def test_grouped_options_must_match_answer_options(raw, tmp_path):
    text = (raw / "SimBenchGrouped.csv").read_text().replace("'C': 'Unsure'}", "'C': 'Other'}", 1)
    (raw / "SimBenchGrouped.csv").write_text(text)
    assert build(raw, tmp_path / "out")["excluded"] == 1


def test_trailing_spaces_are_kept_so_prompts_match_the_release():
    text = "Do you agree? \n\nOptions:\n(A): Yes\n(B): No "
    stem, opts = parse_options(text, ["A", "B"])
    assert stem == "Do you agree? " and opts == {"A": "Yes", "B": "No "}
