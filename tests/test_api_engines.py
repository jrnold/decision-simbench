"""ClaudeVerbalized against a fake Anthropic client; OpenRouterSystemOne against a fake transport."""

import json
from types import SimpleNamespace

import httpx
import pytest
from decision_index.engines.base import NativeAbstention

from simbench_di import generative
from simbench_di.claude import ClaudeVerbalized
from simbench_di.router import GROUP_LEAD, INDIVIDUAL_LEAD, TASKS, OpenRouterSystemOne

Q = {"type": "choice", "instructions": "Pick one?", "criteria": {"A": "Yes", "B": "No"}}


class FakeMessages:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text, stop = self.replies.pop(0)
        return SimpleNamespace(
            id="msg_1",
            model=kwargs["model"],
            stop_reason=stop,
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        )


def claude(*replies, **opts):
    fake = FakeMessages(replies)
    return ClaudeVerbalized("claude-haiku-5-5", client=SimpleNamespace(messages=fake), **opts), fake


def test_claude_sends_the_prompt_and_schema_and_reads_the_text_block():
    eng, fake = claude(('{"A": 70, "B": 30}', "end_turn"))
    resp, raw = eng("persona", {"q": Q})
    assert resp["answers"]["q"]["probabilities"] == pytest.approx({"A": 0.7, "B": 0.3})
    call = fake.calls[0]
    assert call["system"] == "persona"
    assert call["messages"][0]["content"] == generative.user_prompt(Q, "verbalized")
    assert call["output_config"]["format"]["schema"] == generative.verbalized_schema(["A", "B"])
    assert call["output_config"]["effort"] == "low"
    assert "temperature" not in call
    assert raw["q"][0]["usage"] == {"input_tokens": 100, "output_tokens": 20}


def test_claude_retries_an_unparseable_answer():
    eng, fake = claude(('{"A": 0, "B": 0}', "end_turn"), ('{"A": 1, "B": 3}', "end_turn"))
    resp, _ = eng("persona", {"q": Q})
    assert resp["answers"]["q"]["probabilities"] == pytest.approx({"A": 0.25, "B": 0.75})
    assert len(fake.calls) == 2


def test_claude_refusal_is_an_abstention():
    eng, _ = claude(("", "refusal"))
    with pytest.raises(NativeAbstention):
        eng("persona", {"q": Q})


def test_claude_rejects_an_unknown_effort():
    with pytest.raises(ValueError):
        claude(effort="none")


def router(handler, monkeypatch, **opts):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr("simbench_di.router.time.sleep", lambda s: None)
    eng = OpenRouterSystemOne("typesafe/jev-1.14", **opts)
    eng.client = httpx.Client(
        base_url="https://openrouter.ai/api",
        transport=httpx.MockTransport(handler),
        headers=eng.client.headers,
    )
    return eng


ANSWER = {
    "model": "typesafe/jev-1.14",
    "answers": {"q": {"type": "choice", "choice": "A", "probabilities": {"A": 0.6, "B": 0.4}}},
}


def test_router_posts_system_one_and_retries_rate_limits(monkeypatch):
    seen = []

    def handler(req):
        seen.append(req)
        if len(seen) == 1:
            return httpx.Response(429, headers={"retry-after": "1"}, json={"error": "slow down"})
        return httpx.Response(200, json=ANSWER)

    resp, _ = router(handler, monkeypatch)("persona", {"q": Q})
    assert resp["answers"]["q"]["probabilities"] == {"A": 0.6, "B": 0.4}
    assert seen[1].url.path == "/api/v1/systemone"
    assert seen[1].headers["authorization"] == "Bearer k"
    body = json.loads(seen[1].content)
    assert body["model"] == "typesafe/jev-1.14" and body["questions"] == {"q": Q}


def test_router_refusal_is_an_abstention(monkeypatch):
    refusal = {"model": "m", "answers": {"q": {"type": "refusal"}}}
    eng = router(lambda req: httpx.Response(200, json=refusal), monkeypatch)
    with pytest.raises(NativeAbstention):
        eng("persona", {"q": Q})


def test_router_does_not_retry_a_bad_request(monkeypatch):
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(400, json={"error": "bad"})

    with pytest.raises(httpx.HTTPStatusError):
        router(handler, monkeypatch)("persona", {"q": Q})
    assert len(calls) == 1


def test_router_share_task_appends_to_the_instructions_only(monkeypatch):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=ANSWER)

    eng = router(handler, monkeypatch, task="share")
    eng("persona", {"q": Q})
    sent = seen[0]["questions"]["q"]
    assert sent["instructions"] == "Pick one?\n\n" + TASKS["share"]
    assert sent["criteria"] == Q["criteria"] and seen[0]["state"] == "persona"
    assert Q["instructions"] == "Pick one?"  # the row's question is not mutated
    assert eng.provenance["task_text"] == TASKS["share"]


def test_router_individual_task_rewords_the_state_only(monkeypatch):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=ANSWER)

    eng = router(handler, monkeypatch, task="individual")
    eng(GROUP_LEAD + "The year is 2016.", {"q": Q})
    assert seen[0]["state"] == (
        "You are an individual randomly sampled from a group of people with these shared "
        "characteristics:\nThe year is 2016."
    )
    assert seen[0]["state"].startswith(INDIVIDUAL_LEAD)
    assert seen[0]["questions"]["q"]["instructions"] == "Pick one?"  # no share sentence
    assert eng.provenance["task"] == "individual"
    with pytest.raises(ValueError):
        eng("persona", {"q": Q})  # a state without the group lead is not silently sent


def test_router_rejects_an_unknown_task(monkeypatch):
    with pytest.raises(ValueError):
        router(lambda req: httpx.Response(200, json=ANSWER), monkeypatch, task="other")


def test_router_upstream_refusal_is_an_abstention_and_not_retried(monkeypatch):
    calls = []
    body = {"error": {"message": 'OpenAI refused to answer question "q"', "code": 502}}

    def handler(req):
        calls.append(req)
        return httpx.Response(502, json=body)

    with pytest.raises(NativeAbstention):
        router(handler, monkeypatch)("persona", {"q": Q})
    assert len(calls) == 1


def test_router_retries_a_plain_bad_gateway(monkeypatch):
    calls = []

    def handler(req):
        calls.append(req)
        return (
            httpx.Response(502, text="bad gateway")
            if len(calls) == 1
            else httpx.Response(200, json=ANSWER)
        )

    resp, _ = router(handler, monkeypatch)("persona", {"q": Q})
    assert resp == ANSWER and len(calls) == 2
