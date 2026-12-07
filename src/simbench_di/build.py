"""Turn SimBench rows into Decision Index suite rows.

One SimBench scenario becomes one request with one typed `choice` question:

- `state`: the group persona, built the way SimBench's own `generate_answers.py` does
  (fixed lead-in, then the template with its variables filled in).
- `questions.q.instructions`: the question text, up to the option list.
- `questions.q.criteria`: option key to option text.
- `scoring.human_distribution`: the human answer proportions. Engines never see it
  (the runner sends only `state` and `questions`).

Rows that cannot be parsed into a clean option list are written to
`excluded-questions.json` with the reason, never dropped silently.
"""

import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path

from simbench_di import SIMBENCH_REPO, SIMBENCH_REVISION, SPLITS

PERSONA_LEAD = "You are a group of individuals with these shared characteristics:\n"
OPTIONS_MARKER = "\nOptions:\n"
SOURCE = "https://huggingface.co/datasets/" + SIMBENCH_REPO


def dumps(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def parse_options(text, keys):
    """Split an input template into (question stem, {key: option text}), or raise ValueError."""
    start = text.find(f"{OPTIONS_MARKER}({keys[0]}): ")
    if start < 0:
        raise ValueError("option list not found")
    if not text[:start].endswith("\n"):
        raise ValueError("no blank line before the option list")
    # Verbatim apart from the blank line: some questions end in a space, and prompts should match
    # the release.
    stem = text[: start - 1]
    pos = start + len(OPTIONS_MARKER)
    options = {}
    for i, key in enumerate(keys):
        head = f"({key}): "
        if not text.startswith(head, pos):
            raise ValueError(f"expected option {key} at offset {pos - start}")
        body = pos + len(head)
        if i + 1 < len(keys):
            nxt = text.find(f"\n({keys[i + 1]}): ", body)
            if nxt < 0:
                raise ValueError(f"option {keys[i + 1]} not found")
            options[key] = text[body:nxt]
            pos = nxt + 1
        else:
            options[key] = text[body:]
    if not stem.strip() or any(not v.strip() for v in options.values()):
        raise ValueError("empty question or option")
    return stem, options


def literal(s, default=None):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return default


def persona(template, variables):
    text = str(template)
    for name, value in (variables or {}).items():
        text = text.replace("{" + name + "}", str(value))
    if "{" in text and "}" in text:
        raise ValueError("unfilled persona variable")
    return PERSONA_LEAD + text


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q, strict=True))


def convert_row(split, rec):
    """Return a suite row for one CSV record, or raise ValueError with the reason."""
    human = literal(rec["human_answer"])
    if not isinstance(human, dict) or len(human) < 2:
        raise ValueError("human_answer is not a distribution over two or more options")
    keys = list(human)
    total = sum(human.values())
    if not total > 0 or any(v < 0 for v in human.values()):
        raise ValueError("human_answer has no mass")
    dist = {k: v / total for k, v in human.items()}
    stem, criteria = parse_options(rec["input_template"], keys)
    if rec.get("answer_options") and literal(rec["answer_options"]) != criteria:
        raise ValueError("options parsed from input_template differ from answer_options")
    state = persona(rec["group_prompt_template"], literal(rec["group_prompt_variable_map"], {}))
    questions = {"q": {"type": "choice", "instructions": stem, "criteria": criteria}}
    top = max(dist.values())
    modal = [k for k, v in dist.items() if abs(v - top) < 1e-9]
    n = len(keys)
    rid = f"simbench-{split.lower()}-{int(rec['Unnamed: 0']):05d}"
    payload = {"state": state, "questions": questions}
    payload_sha = hashlib.sha256(dumps(payload).encode()).hexdigest()
    return {
        "id": rid,
        "family": rec["dataset_name"],
        "split": SPLITS[split],
        "state": state,
        "questions": questions,
        "expected": {"q": modal[0]},
        "scoring": {
            "type": "human_distribution",
            "human_distribution": dist,
            "modal": modal,
            "tv_uniform": tv(list(dist.values()), [1 / n] * n),
        },
        "metadata": {
            "group_size": int(rec["group_size"]),
            "auxiliary": literal(rec["auxiliary"], rec["auxiliary"]),
            "group_prompt_template": rec["group_prompt_template"],
            "group_prompt_variable_map": literal(rec["group_prompt_variable_map"], {}),
            "source_row": int(rec["Unnamed: 0"]),
        },
        "_evaluation": {
            "run_id": rid,
            "dataset": rec["dataset_name"],
            "group_id": rid,
            "track": f"{split}/{rec['dataset_name']}",
            "source_path": f"{SPLITS[split]}.csv",
            "payload_sha256": payload_sha,
            "proxy_tokens": len(dumps(payload)) // 4,
            "benchmark_origin": "SimBench",
        },
    }


def read_csv(path):
    """Return CSV records as dicts with a "Unnamed: 0" source row index.

    SimBenchPop.csv carries the index in an unnamed first column. SimBenchGrouped.csv has none
    and a different column set, so its index is the row position.
    """
    with open(path, newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    for i, rec in enumerate(records):
        rec["Unnamed: 0"] = rec.pop("") if "" in rec else str(i)
    return sorted(records, key=lambda r: int(r["Unnamed: 0"]))


def build(raw="data/raw/simbench", out="data/processed/suite"):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, excluded, source = [], [], {}
    for split, name in SPLITS.items():
        path = raw / f"{name}.csv"
        source[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for rec in read_csv(path):
            try:
                rows.append(convert_row(split, rec))
            except ValueError as exc:
                excluded.append(
                    {
                        "id": f"simbench-{split.lower()}-{int(rec['Unnamed: 0']):05d}",
                        "dataset": rec["dataset_name"],
                        "reason": str(exc),
                    }
                )
    benchmarks = {}
    for r in rows:
        b = benchmarks.setdefault(
            r["_evaluation"]["track"], {"requests": 0, "tv_uniform_sum": 0.0, "options": 0}
        )
        b["requests"] += 1
        b["tv_uniform_sum"] += r["scoring"]["tv_uniform"]
        b["options"] += len(r["questions"]["q"]["criteria"])
    by_dataset = {}
    for track, b in benchmarks.items():
        d = by_dataset.setdefault(track.split("/", 1)[1], [0, 0.0])
        d[0] += b["requests"]
        d[1] += b["tv_uniform_sum"]
    for i, track in enumerate(sorted(benchmarks), start=1):
        b = benchmarks[track]
        b["catalog_id"] = i
        b["tv_uniform"] = b.pop("tv_uniform_sum") / b["requests"]
        b["mean_options"] = b.pop("options") / b["requests"]
    for r in rows:
        r["_evaluation"]["catalog_id"] = benchmarks[r["_evaluation"]["track"]]["catalog_id"]
    rows_path = out / "rows.jsonl.gz"
    with (
        open(rows_path, "wb") as raw_f,
        gzip.GzipFile(fileobj=raw_f, mode="wb", mtime=0, filename="") as gz,
    ):
        for r in rows:
            gz.write((dumps(r) + "\n").encode())
    manifest = {
        "source": {
            "dataset": SOURCE,
            "revision": SIMBENCH_REVISION,
            "license": "CC BY-NC-SA 4.0",
            "files_sha256": source,
        },
        "requests": len(rows),
        "excluded": len(excluded),
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "benchmarks": {k: benchmarks[k] for k in sorted(benchmarks)},
        "dataset_tv_uniform": {k: v[1] / v[0] for k, v in sorted(by_dataset.items())},
        "note": "tv_uniform is the mean total-variation distance between the human distribution and a uniform guess over the options; it is the zero point of the SimBench score.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / "excluded-questions.json").write_text(json.dumps(excluded, indent=2) + "\n")
    return manifest
