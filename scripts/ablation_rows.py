"""Rows files for the group-description test on the five grouped surveys (SimBenchGrouped).

Each grouped row's group description is a country (and year), plus, in most rows, one attribute
sentence naming a subgroup. The test covers one kind of attribute per survey (`ATTRIBUTE`: age,
religion, education, or ideology); rows named by any other attribute (gender, income, ...) are
treated as rows without one. Three variants change only the row's `state`;
the question, the observed shares, and the `run_id` stay as they are, so a variant's answers score
against the same targets as the original run:

- `attr-removed`: the attribute sentence is deleted, leaving the country and year. Only rows with
  an attribute are written, since the others would be unchanged.
- `attr-shuffled`: the attribute's value is replaced by a different value of the same attribute,
  drawn at random (seed `SEED`) from the values that occur in the same survey. Only rows with an
  attribute are written.
- `no-description`: the whole group description is replaced by `NO_DESCRIPTION`. Every grouped
  row is written.

The original description is kept in `metadata.ablation.original` for checking.

Usage: ablation_rows.py <rows.jsonl.gz> <out_dir>
"""

import gzip
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

GROUP_LEAD = "You are a group of individuals with these shared characteristics:\n"
NO_DESCRIPTION = "You are a group of individuals."
SEED = 20261127
ATTRIBUTE = {  # survey -> pattern with the value as group 1
    "Afrobarometer": r" ?You are in the (.+?) age group\.",
    "ESS": r" ?You are in the (.+?) age group\.",
    "ISSP": r" ?Your religion is (.+?)\.(?= |$)",
    "LatinoBarometro": r" ?Your highest level of education is: (.+?)\.(?= |$)",
    "OpinionQA": r" ?On the ideological spectrum, you consider yourself (.+?)\.(?= |$)",
}


def read_rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def with_state(row, persona, variant):
    out = json.loads(json.dumps(row))
    original = row["metadata"]["group_prompt_template"]
    out["state"] = persona if variant == "no-description" else GROUP_LEAD + persona
    out["metadata"]["group_prompt_template"] = persona
    out["metadata"]["ablation"] = {"variant": variant, "original": original}
    return out


def main(rows_path, out_dir):
    grouped = [r for r in read_rows(rows_path) if r["split"] == "SimBenchGrouped"]
    if any(not r["state"].startswith(GROUP_LEAD) for r in grouped):
        raise RuntimeError("a grouped row's state does not start with the group lead")
    values = defaultdict(set)
    for r in grouped:
        m = re.search(ATTRIBUTE[r["family"]], r["metadata"]["group_prompt_template"])
        if m:
            values[r["family"]].add(m.group(1))
    rng = random.Random(SEED)
    removed, shuffled, none = [], [], []
    for r in grouped:
        fam, persona = r["family"], r["metadata"]["group_prompt_template"]
        none.append(with_state(r, NO_DESCRIPTION, "no-description"))
        m = re.search(ATTRIBUTE[fam], persona)
        if not m:
            continue
        removed.append(
            with_state(r, (persona[: m.start()] + persona[m.end() :]).strip(), "attr-removed")
        )
        other = rng.choice(sorted(values[fam] - {m.group(1)}))
        swapped = persona[: m.start(1)] + other + persona[m.end(1) :]
        shuffled.append(with_state(r, swapped, "attr-shuffled"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("attr-removed", removed),
        ("attr-shuffled", shuffled),
        ("no-description", none),
    ):
        write_rows(out / f"{name}.jsonl.gz", rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main(*sys.argv[1:])
