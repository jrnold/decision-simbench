"""claude_batch.run_batch against a fake Message Batches client."""

import gzip
import json
from types import SimpleNamespace

import pytest

from simbench_di import claude_batch, generative
from simbench_di.claude import request_params

Q = {"type": "choice", "instructions": "Pick one?", "criteria": {"A": "Yes", "B": "No"}}


def row(run_id):
    return {
        "_evaluation": {"run_id": run_id, "track": "Pop/X", "dataset": "X"},
        "state": f"persona {run_id}",
        "questions": {"q": Q},
    }


def msg(text, stop="end_turn"):
    return SimpleNamespace(
        id="msg",
        model="claude-haiku-5-5",
        stop_reason=stop,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class FakeBatches:
    """Replies per run_id, one per round: a message, or a result type such as 'expired'."""

    def __init__(self, replies):
        self.replies, self.created, self.store = replies, [], {}

    def create(self, requests):
        bid = f"b{len(self.created)}"
        self.created.append(list(requests))
        out = []
        for r in requests:
            reply = self.replies[r["custom_id"]].pop(0)
            res = (
                SimpleNamespace(type="succeeded", message=reply)
                if not isinstance(reply, str)
                else SimpleNamespace(type=reply)
            )
            out.append(SimpleNamespace(custom_id=r["custom_id"], result=res))
        self.store[bid] = out
        return SimpleNamespace(id=bid)

    def retrieve(self, bid):
        return SimpleNamespace(processing_status="ended")

    def results(self, bid):
        return iter(self.store[bid])


def run(tmp_path, replies, ids):
    rows = tmp_path / "rows.jsonl.gz"
    with gzip.open(rows, "wt") as f:
        for i in ids:
            f.write(json.dumps(row(i)) + "\n")
    fake = FakeBatches(replies)
    client = SimpleNamespace(messages=SimpleNamespace(batches=fake))
    out = tmp_path / "run"
    claude_batch.run_batch(rows, out, "claude-haiku-5-5", client=client, log=lambda *_: None)
    results = {r["run_id"]: r for r in map(json.loads, (out / "results.jsonl").open())}
    return results, fake, rows, client, out


def test_rounds_resend_only_unparsed_and_expired_rows(tmp_path):
    replies = {
        "ok": [msg('{"A": 70, "B": 30}')],
        "retry": [msg('{"A": 0, "B": 0}'), msg('{"A": 1, "B": 3}')],
        "refuse": [msg("", "refusal")],
        "expire": ["expired", "expired", "expired"],
    }
    results, fake, *_ = run(tmp_path, replies, list(replies))
    assert [len(c) for c in fake.created] == [4, 2, 1]
    assert results["ok"]["status"] == "ok"
    probs = results["retry"]["response"]["answers"]["q"]["probabilities"]
    assert probs == pytest.approx({"A": 0.25, "B": 0.75})
    assert len(results["retry"]["raw_output"]["q"]) == 2
    assert results["refuse"]["status"] == "abstained"
    assert results["expire"]["status"] == "error"


def test_requests_match_the_synchronous_engine(tmp_path):
    _, fake, *_ = run(tmp_path, {"a": [msg('{"A": 1, "B": 1}')]}, ["a"])
    sent = fake.created[0][0]
    assert sent["custom_id"] == "a"
    assert sent["params"] == request_params("claude-haiku-5-5", "persona a", Q, "low", 4096)
    assert sent["params"]["messages"][0]["content"] == generative.user_prompt(Q, "verbalized")


def test_rerun_submits_nothing_new(tmp_path):
    _, fake, rows, client, out = run(tmp_path, {"a": [msg('{"A": 1, "B": 1}')]}, ["a"])
    claude_batch.run_batch(rows, out, "claude-haiku-5-5", client=client, log=lambda *_: None)
    assert len(fake.created) == 1
    assert len((out / "results.jsonl").read_text().splitlines()) == 1


def test_rerun_with_other_settings_is_refused(tmp_path):
    _, _, rows, client, out = run(tmp_path, {"a": [msg('{"A": 1, "B": 1}')]}, ["a"])
    with pytest.raises(SystemExit):
        claude_batch.run_batch(rows, out, "claude-sonnet-5-5", client=client)
