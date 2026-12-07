import csv

import pytest

POP_HEADER = [
    "",
    "group_prompt_template",
    "group_prompt_variable_map",
    "input_template",
    "auxiliary",
    "group_size",
    "human_answer",
    "dataset_name",
]
GROUPED_HEADER = [
    "group_prompt_template",
    "group_prompt_variable_map",
    "input_template",
    "input_variable_map",
    "output_format",
    "answer_options",
    "auxiliary",
    "group_size",
    "human_answer",
    "wave",
    "dataset_name",
]

MORAL = "You will be presented with a dilemma.\n\nOptions:\n(A): Stay, outcome: the car continues.\nDead:\n * 1 woman\n * 2 men\n(B): Swerve, outcome: the car crashes.\nDead:\n * 1 boy"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    write_csv(
        d / "SimBenchPop.csv",
        POP_HEADER,
        [
            [
                0,
                "You are a worker from {country}.",
                "{'country': 'Peru'}",
                "Pick one?\n\nOptions:\n(A): Yes\n(B): No",
                "{}",
                100,
                "{'A': 75.0, 'B': 25.0}",
                "Toy",
            ],
            [1, "You are a worker.", "{}", MORAL, "{}", 50, "{'A': 50.0, 'B': 50.0}", "Toy"],
            [
                2,
                "You are a worker.",
                "{}",
                "Rate it.\n\nOptions:\n(A): low\n(B): mid\n(C): high",
                "{}",
                80,
                "{'A': 10.0, 'B': 60.0, 'C': 30.0}",
                "Other",
            ],
        ],
    )
    opts = "{'A': 'Yes', 'B': 'No', 'C': 'Unsure'}"
    write_csv(
        d / "SimBenchGrouped.csv",
        GROUPED_HEADER,
        [
            [
                "You are from Peru.",
                "{'country': 'Peru'}",
                "Agree?\n\nOptions:\n(A): Yes\n(B): No\n(C): Unsure",
                "{}",
                "choice",
                opts,
                "{}",
                300,
                "{'A': 20.0, 'B': 70.0, 'C': 10.0}",
                "1.0",
                "Toy",
            ],
            [
                "You are from Chile.",
                "{'country': 'Chile'}",
                "Agree?\n\nOptions:\n(A): Yes\n(B): No\n(C): Unsure",
                "{}",
                "choice",
                opts,
                "{}",
                300,
                "{'A': 40.0, 'B': 40.0, 'C': 20.0}",
                "1.0",
                "Toy",
            ],
        ],
    )
    return d


@pytest.fixture
def moral():
    return MORAL
