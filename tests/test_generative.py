import pytest

from simbench_di import generative
from simbench_di.build import build, read_csv
from simbench_di.score import read_jsonl

Q = {"type": "choice", "instructions": "Pick one?", "criteria": {"A": "Yes", "B": "No"}}


def test_token_prob_prompt_matches_the_release():
    assert generative.user_prompt(Q, "token_prob") == (
        "**Question**: Pick one?\n\nOptions:\n(A): Yes\n(B): No\n"
        "Do not provide any explanation, only answer with one of the following options: A, B.\n**Answer**: ("
    )


def test_verbalized_prompt_matches_the_release():
    p = generative.user_prompt(Q, "verbalized")
    assert p.startswith(
        "**Question**: Pick one?\n\nOptions:\n(A): Yes\n(B): No\n\nEstimate what percentage"
    )
    assert (
        'Use this exact valid JSON format: {"A": X, "B": X} and do NOT include anything else.' in p
    )
    assert p.endswith("Replace X with your estimated percentages for each option.\n**Answer**:")


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError, match="unknown method"):
        generative.user_prompt(Q, "other")


def test_input_template_round_trips_the_source_text(raw, tmp_path):
    build(raw, tmp_path / "s")
    rows = {r["id"]: r for r in read_jsonl(tmp_path / "s" / "rows.jsonl.gz")}
    for split, name in (("pop", "SimBenchPop"), ("grouped", "SimBenchGrouped")):
        for rec in read_csv(raw / f"{name}.csv"):
            row = rows[f"simbench-{split}-{int(rec['Unnamed: 0']):05d}"]
            assert generative.input_template(row["questions"]["q"]) == rec["input_template"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"A": 75, "B": 25}', {"A": 0.75, "B": 0.25}),
        ('Sure! {"A": 30, "B": 30}', {"A": 0.5, "B": 0.5}),
        ('{"B": 25, "A": 75}', {"A": 0.75, "B": 0.25}),  # reordered: keyed, not positional
        ('{"A": 75, "B": 25, "C": 10}', {"A": 0.75, "B": 0.25}),  # extra key ignored
        ('{"A": 75%, "B": 25%}', {"A": 0.75, "B": 0.25}),  # lenient repair
        ("{A: 60, B: 40,}", {"A": 0.6, "B": 0.4}),
        ('{"A": "60", "B": "40"}', {"A": 0.6, "B": 0.4}),
    ],
)
def test_parse_verbalized(text, expected):
    assert generative.parse_verbalized(text, ["A", "B"]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "I think A.",
        '{"A": 100}',
        '{"A": 0, "B": 0}',
        '{"A": -5, "B": 105}',
        '{"A": "x", "B": 1}',
        "",
    ],
)
def test_parse_verbalized_rejects_bad_answers(text):
    with pytest.raises(ValueError, match=r"."):
        generative.parse_verbalized(text, ["A", "B"])


def test_answer_is_a_valid_kit_choice():
    a = generative.answer({"A": 0.2, "B": 0.8})
    assert a == {"type": "choice", "choice": "B", "probabilities": {"A": 0.2, "B": 0.8}}
