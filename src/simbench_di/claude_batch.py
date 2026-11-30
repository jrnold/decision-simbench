"""Claude verbalized runs through the Message Batches API (half the price of `claude-verbalized`).

Each request is built by `claude.request_params`, so the prompt, schema, effort and max_tokens are
the same as the synchronous engine's. Requests are sent in rounds: round 1 sends every row, and each
later round resends the rows whose answer did not parse or whose batch request errored or expired,
up to `MAX_ATTEMPTS` attempts, as the synchronous engine retries. A refusal ends a row as an
abstention.

The output directory holds:

- `batches.jsonl`: one line per submitted batch (round, batch id, request count). A rerun polls an
  unfinished batch instead of submitting again, so stopping and restarting costs nothing.
- `attempts.jsonl`: every batch result as it came back, keyed by `run_id`.
- `results.jsonl`: one final record per row in the kit runner's format (`status` ok, abstained or
  error, `response.answers`, `raw_output`), which `score` reads unchanged.
"""

import collections
import datetime as dt
import gzip
import json
import time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from simbench_di import generative
from simbench_di.claude import EFFORTS, MAX_ATTEMPTS, message_record, request_params

POLL_SECONDS = 60


def _now():
    return dt.datetime.now(dt.UTC).isoformat()


def _read_jsonl(path):
    if not path.exists():
        return []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append(path, records):
    with path.open("a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _outcome(row, attempts):
    """Final status of a row from its attempts so far, or None if it should be resent."""
    keys = list(row["questions"]["q"]["criteria"])
    last = attempts[-1]
    if last.get("stop_reason") == "refusal":
        return "abstained", None
    if last.get("type") == "succeeded":
        try:
            return "ok", generative.parse_verbalized(last["text"], keys)
        except ValueError:
            pass
    if len(attempts) >= MAX_ATTEMPTS:
        return "error", None
    return None, None


def _final_record(row, model, status, probs, attempts):
    e = row["_evaluation"]
    rec = {
        **e,
        "engine": "simbench_di.claude_batch",
        "payload": {"state": row["state"], "questions": row["questions"]},
        "status": status,
        "raw_output": {"q": attempts},
        "completed_utc": _now(),
    }
    if status == "ok":
        rec["response"] = {"model": model, "answers": {"q": generative.answer(probs)}}
    elif status == "error":
        rec["error"] = f"no parseable answer in {len(attempts)} attempts"
    return rec


def _attempt(result):
    r = result.result
    base = {"run_id": result.custom_id, "type": r.type}
    if r.type == "succeeded":
        return {**base, **message_record(r.message)}
    if r.type == "errored":
        return {
            **base,
            "error": r.error.model_dump() if hasattr(r.error, "model_dump") else str(r.error),
        }
    return base


def _settings(out, model, effort, max_tokens, rows_path):
    """Write `environment.json`, or refuse to resume a run made with other settings."""
    env = out / "environment.json"
    settings = {
        "engine": "simbench_di.claude_batch",
        "model": model,
        "effort": effort,
        "max_tokens": max_tokens,
        "rows_path": str(rows_path),
        "api": "anthropic-message-batches",
        "sdk": f"anthropic {anthropic.__version__}",
        "format": "output_config.format json_schema",
    }
    if not env.exists():
        env.write_text(json.dumps(settings, indent=2) + "\n")
        return
    old = json.loads(env.read_text())
    if any(old.get(k) != v for k, v in settings.items() if k != "sdk"):
        raise SystemExit(f"{out} holds a run with different settings: {old}")


def _collect(client, b, attempts_path, log):
    """Wait for batch `b` to end and append its results to `attempts.jsonl`."""
    while True:
        status = client.messages.batches.retrieve(b["batch_id"])
        if status.processing_status == "ended":
            break
        c = status.request_counts
        log(
            f"round {b['round']} {b['batch_id']}: {c.processing} processing, "
            f"{c.succeeded} succeeded, {c.errored} errored"
        )
        time.sleep(POLL_SECONDS)
    new = [
        {**_attempt(r), "batch_id": b["batch_id"], "round": b["round"]}
        for r in client.messages.batches.results(b["batch_id"])
    ]
    _append(attempts_path, new)
    log(f"round {b['round']} {b['batch_id']}: collected {len(new)}")


def _close_out(rows, attempts, done, model):
    """Final records for rows with an outcome, and the run_ids to send again."""
    finals, resend = [], []
    for run_id, row in rows.items():
        if run_id in done:
            continue
        tries = attempts.get(run_id, [])
        status, probs = _outcome(row, tries) if tries else (None, None)
        if status:
            finals.append(_final_record(row, model, status, probs, tries))
        else:
            resend.append(run_id)
    return finals, resend


def _submit(client, rows, resend, rnd, *, model, effort, max_tokens):
    requests = [
        Request(
            custom_id=run_id,
            params=MessageCreateParamsNonStreaming(
                **request_params(
                    model, rows[run_id]["state"], rows[run_id]["questions"]["q"], effort, max_tokens
                )
            ),
        )
        for run_id in resend
    ]
    batch = client.messages.batches.create(requests=requests)
    return {"round": rnd, "batch_id": batch.id, "requests": len(requests), "submitted_utc": _now()}


def run_batch(rows_path, out, model, *, effort="low", max_tokens=4096, client=None, log=print):
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}")
    client = client or anthropic.Anthropic(max_retries=8)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _settings(out, model, effort, max_tokens, rows_path)
    rows = {r["_evaluation"]["run_id"]: r for r in _read_jsonl(Path(rows_path))}
    batches_path, attempts_path, results_path = (
        out / "batches.jsonl",
        out / "attempts.jsonl",
        out / "results.jsonl",
    )
    while True:
        attempts = {}
        for a in _read_jsonl(attempts_path):
            attempts.setdefault(a["run_id"], []).append(a)
        batches = _read_jsonl(batches_path)
        collected = {a["batch_id"] for v in attempts.values() for a in v}
        pending = [b for b in batches if b["batch_id"] not in collected]
        if pending:
            _collect(client, pending[0], attempts_path, log)
            continue

        done = {r["run_id"] for r in _read_jsonl(results_path)}
        finals, resend = _close_out(rows, attempts, done, model)
        _append(results_path, finals)
        if not resend:
            counts = collections.Counter(r["status"] for r in _read_jsonl(results_path))
            log(f"done: {dict(counts)}")
            return results_path

        rnd = 1 + max((b["round"] for b in batches), default=0)
        b = _submit(client, rows, resend, rnd, model=model, effort=effort, max_tokens=max_tokens)
        _append(batches_path, [b])
        log(f"round {rnd}: submitted {b['batch_id']} with {b['requests']} requests")
