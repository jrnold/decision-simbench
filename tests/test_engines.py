"""VerbalizedChat against a fake endpoint, with a stand-in for the kit's engine base classes."""

import importlib
import io
import json
import sys
import types
import urllib.error

import pytest

from simbench_di import generative

Q = {"type": "choice", "instructions": "Pick one?", "criteria": {"A": "Yes", "B": "No"}}


@pytest.fixture
def engines(monkeypatch):
    base = types.ModuleType("decision_index.engines")

    class Engine:
        def __init__(self, **options):
            self.options = options

    class Unsupported(ValueError):  # noqa: N818  # same name as the kit's class
        pass

    setattr(base, "Engine", Engine)  # noqa: B010
    setattr(base, "Unsupported", Unsupported)  # noqa: B010
    monkeypatch.setitem(sys.modules, "decision_index", types.ModuleType("decision_index"))
    monkeypatch.setitem(sys.modules, "decision_index.engines", base)
    monkeypatch.delitem(sys.modules, "simbench_di.engines", raising=False)
    return importlib.import_module("simbench_di.engines")


def reply(text):
    return {"choices": [{"message": {"content": text}}]}


def test_schema_lists_every_option_and_nothing_else():
    s = generative.verbalized_schema(["A", "B", "C"])
    assert s["required"] == ["A", "B", "C"] and s["additionalProperties"] is False
    assert s["properties"] == {k: {"type": "integer"} for k in "ABC"}
    fmt = generative.response_format(["A"], "json_schema")
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert generative.response_format(["A"], "none") is None
    with pytest.raises(ValueError, match="unknown"):
        generative.response_format(["A"], "xml")


def test_sends_the_schema_and_the_unchanged_prompt(engines):
    eng = engines.VerbalizedChat(model="m")
    sent = []
    eng._post = lambda p: sent.append(p) or reply('{"A": 70, "B": 30}')
    resp, _ = eng("You are a group of individuals with these shared characteristics:\nX", {"q": Q})
    assert resp["answers"]["q"]["probabilities"] == pytest.approx({"A": 0.7, "B": 0.3})
    assert sent[0]["response_format"]["json_schema"]["schema"]["required"] == ["A", "B"]
    assert sent[0]["messages"][1]["content"] == generative.user_prompt(Q, "verbalized")


def test_falls_back_when_the_schema_is_rejected_and_stays_there(engines):
    eng = engines.VerbalizedChat(model="m")
    sent = []

    def post(p):
        sent.append(p.get("response_format", {}).get("type"))
        if p.get("response_format", {}).get("type") == "json_schema":
            raise engines.FormatRejectedError("json_schema not supported")
        return reply('{"A": 50, "B": 50}')

    eng._post = post
    eng("s", {"q": Q})
    eng("s", {"q": Q})
    assert sent == ["json_schema", "json_object", "json_object"]
    assert eng.runtime() == {"response_format": "json_object"}


def test_a_fixed_format_does_not_fall_back(engines):
    eng = engines.VerbalizedChat(model="m", format="json_schema")

    def post(p):
        raise engines.FormatRejectedError("no")

    eng._post = post
    with pytest.raises(engines.FormatRejectedError):
        eng("s", {"q": Q})


def test_unparseable_answers_are_retried_then_fail(engines):
    eng = engines.VerbalizedChat(model="m", format="none")
    temps = []
    eng._post = lambda p: temps.append(p["temperature"]) or reply("no idea")
    with pytest.raises(ValueError, match="5 attempts"):
        eng("s", {"q": Q})
    assert temps == [engines.TEMPERATURE_FIRST, 1, 1, 1, 1]
    assert "response_format" not in json.dumps(temps)


@pytest.mark.parametrize(
    ("code", "body", "rejected"),
    [
        (400, "response_format json_schema is not supported", True),
        (422, "Invalid schema for response_format", True),
        (400, "maximum context length exceeded", False),
        (500, "response_format", False),
    ],
)
def test_http_errors_about_the_format_are_recognized(engines, monkeypatch, code, body, rejected):
    def urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, code, "err", {}, io.BytesIO(body.encode()))  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(engines.urllib.request, "urlopen", urlopen)
    eng = engines.VerbalizedChat(model="m")
    payload = {"response_format": {"type": "json_schema"}}
    expected = engines.FormatRejectedError if rejected else urllib.error.HTTPError
    with pytest.raises(expected):
        eng._post(payload)


def test_bad_format_option_is_an_error(engines):
    with pytest.raises(ValueError, match="format must be"):
        engines.VerbalizedChat(model="m", format="yaml")


def test_extra_request_fields_are_sent(engines):
    eng = engines.VerbalizedChat(model="m", extra={"reasoning_effort": "none"})
    sent = []
    eng._post = lambda p: sent.append(p) or reply('{"A": 70, "B": 30}')
    eng("persona", {"q": Q})
    assert sent[0]["reasoning_effort"] == "none"
    assert eng.provenance["request_options"] == {"reasoning_effort": "none"}
