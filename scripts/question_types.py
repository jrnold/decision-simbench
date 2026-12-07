"""What do the SimBench survey questions ask for: an opinion, a behavior, or a background fact?

Two steps:

- `label` (paid, frozen DVC stage): collect the distinct question texts in the seven surveys and
  have Claude Haiku 5.5 label each as `background` (a fact about the respondent or their household),
  `behavior` (something the respondent does), `opinion` (an attitude, belief, evaluation, or
  preference), or `knowledge` (a question with a correct answer). The questions go in chunks of
  40, at most 600 characters each. Writes `labels.parquet`: dataset, question text, number of rows
  (question-group pairs, both splits), label, model.
- `summarize`: count distinct questions and rows by dataset and label. Writes
  `question-types.csv`, with an `All` dataset for the seven surveys together.

The labels are a model's and were spot-checked by hand, not coded by people. The post cites the
background and behavior shares in "What this doesn't show".

Usage:
    question_types.py label <rows.jsonl.gz> <labels.parquet>
    question_types.py summarize <labels.parquet> <question-types.csv>
"""

import json
import sys
from pathlib import Path

import duckdb

SURVEYS = (
    "Afrobarometer",
    "ESS",
    "GlobalOpinionQA",
    "ISSP",
    "LatinoBarometro",
    "OpinionQA",
    "TISP",
)
LABELS = ("background", "behavior", "opinion", "knowledge")
MODEL = "claude-haiku-5-5"
CHUNK = 40
MAX_CHARS = 600
PROMPT = """Classify each survey question by what it asks the respondent for.

- background: a fact about the respondent or their household or family: age, sex, income or its source, job or employment, education, religion or denomination, marital or partner status, household members, health status, where they live, a parent's job or education, citizenship, union membership.
- behavior: something the respondent does or did: voting, media use, how often they do an activity, participation, purchases.
- opinion: an attitude, belief, value, evaluation, feeling, trust, preference, or agreement with a statement, including closeness to a party and self-placement on a political or social scale.
- knowledge: a question with a factually correct answer the respondent may or may not know.

Reply with only a JSON object mapping each question number to one label.

Questions:
"""  # noqa: E501


def survey_questions(rows_path):
    """Distinct survey question texts with their row counts, sorted by dataset and text."""
    return duckdb.execute(
        f"""
        select split_part("_evaluation".track, '/', 2) as ds, questions.q.instructions as ins,
               count(*) as n
        from read_json_auto('{rows_path}', format = 'newline_delimited', union_by_name = true,
                            maximum_object_size = 100000000)
        where split_part("_evaluation".track, '/', 2) in {SURVEYS}
        group by 1, 2
        order by 1, 2
        """  # noqa: S608 (paths come from the command line)
    ).fetchall()


def label(rows_path, out_path):
    import anthropic  # noqa: PLC0415  (only the paid step needs it)
    import pandas as pd  # noqa: PLC0415

    client = anthropic.Anthropic()
    qs = survey_questions(rows_path)
    labels = {}
    for start in range(0, len(qs), CHUNK):
        chunk = qs[start : start + CHUNK]
        body = "\n".join(
            f"{start + i}: {ins.strip()[:MAX_CHARS]}" for i, (_, ins, _) in enumerate(chunk)
        )
        msg = client.messages.create(
            model=MODEL, max_tokens=2000, messages=[{"role": "user", "content": PROMPT + body}]
        )
        text = next(b.text for b in msg.content if b.type == "text")
        labels |= {
            int(k): v for k, v in json.loads(text[text.index("{") : text.rindex("}") + 1]).items()
        }
        print(f"{len(labels)} of {len(qs)}", file=sys.stderr)
    missing = [i for i in range(len(qs)) if i not in labels]
    if missing:
        raise RuntimeError(f"no label for questions {missing}")
    bad = set(labels.values()) - set(LABELS)
    if bad:
        raise RuntimeError(f"unknown labels {bad}")
    df = pd.DataFrame(
        [(ds, ins, n, labels[i]) for i, (ds, ins, n) in enumerate(qs)],
        columns=["ds", "ins", "n", "label"],
    )
    df["model"] = MODEL
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, compression="zstd")


def summarize(labels_path, out_path):
    duckdb.sql(
        f"""
        copy (
            with t as (
                select ds, label, count(*) as questions, sum(n) as rows
                from '{labels_path}' group by all
                union all
                select 'All', label, count(*), sum(n) from '{labels_path}' group by all
            )
            select *,
                   round(100 * questions / sum(questions) over (partition by ds), 1) as pct_q,
                   round(100 * rows / sum(rows) over (partition by ds), 1) as pct_rows
            from t
            order by ds = 'All' desc, ds, label
        ) to '{out_path}' (header)
        """  # noqa: S608
    )


if __name__ == "__main__":
    {"label": label, "summarize": summarize}[sys.argv[1]](*sys.argv[2:])
