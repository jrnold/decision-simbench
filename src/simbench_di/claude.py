"""Claude models through the Anthropic SDK, asked SimBench's verbalized question.

Loadable by the kit's runner as `simbench_di.claude:ClaudeVerbalized` (alias `claude-verbalized`).
The prompt is the same as `VerbalizedChat`'s: the persona as the system prompt and SimBench's
verbalized user prompt word for word. The answer format is enforced with structured outputs
(`output_config.format`) using the same per-question schema.

Differences from the release, forced by the current models:

- No temperature: the API no longer takes sampling parameters, so the release's 0.0001-then-1
  retry schedule cannot be reproduced. Retries resend the same request.
- Thinking cannot be turned off on Claude Opus 5.5, so every model runs with its default
  adaptive thinking and an explicit effort level (default `low`, the same for all models so they
  are compared on equal terms).
- No server-side refusal fallback: a fallback would answer with a different model and mix two
  models' answers in one run. A refusal is recorded as an abstention instead.
"""

import time
from typing import Literal, cast, override

import anthropic
from decision_index.engines.base import Engine, NativeAbstention, Unsupported

from simbench_di import generative

MAX_ATTEMPTS = 3
Effort = Literal["low", "medium", "high", "xhigh", "max"]
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def request_params(model, state, question, effort, max_tokens):
    """Messages API parameters for one SimBench question; shared with the batch path."""
    keys = list(question["criteria"])
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": state,
        "messages": [{"role": "user", "content": generative.user_prompt(question, "verbalized")}],
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": generative.verbalized_schema(keys)},
        },
    }


def message_record(msg):
    """The fields of a Messages API response kept in `raw_output`."""
    return {
        "id": msg.id,
        "model": msg.model,
        "stop_reason": msg.stop_reason,
        "text": next((b.text for b in msg.content if b.type == "text"), ""),
        "usage": {
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens,
        },
    }


class ClaudeVerbalized(Engine):
    name = "claude-verbalized"
    latency = "Wall time of the Messages API calls for one request, retries included."

    def __init__(self, model, *, effort="low", max_tokens=4096, client=None, **options):
        super().__init__(**options)
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}")
        self.model, self.max_tokens = model, int(max_tokens)
        self.effort = cast("Effort", effort)
        # The SDK retries 408/409/429/5xx and connection errors with backoff.
        self.client = client or anthropic.Anthropic(max_retries=8)
        self.provenance = {
            "kind": "generative",
            "method": "verbalized",
            "api": "anthropic-messages",
            "sdk": f"anthropic {anthropic.__version__}",
            "model": model,
            "effort": effort,
            "max_tokens": self.max_tokens,
            "format": "output_config.format json_schema",
        }

    @override
    def runtime(self):
        return {"effort": self.effort}

    def _ask(self, state, question):
        keys = list(question["criteria"])
        params = request_params(self.model, state, question, self.effort, self.max_tokens)
        attempts = []
        for _ in range(MAX_ATTEMPTS):
            t = time.perf_counter()
            msg = self.client.messages.create(**params)
            raw = {**message_record(msg), "ms": (time.perf_counter() - t) * 1000}
            text = raw["text"]
            attempts.append(raw)
            if msg.stop_reason == "refusal":
                raise NativeAbstention({"attempts": attempts})
            try:
                return generative.parse_verbalized(text, keys), attempts
            except ValueError:
                continue  # e.g. cut off at max_tokens, or all zeros
        raise ValueError(f"no parseable answer in {MAX_ATTEMPTS} attempts: {attempts[-1]}")

    @override
    def __call__(self, state, questions):
        answers, raw = {}, {}
        for key, q in questions.items():
            if q["type"] != "choice":
                raise Unsupported("only choice questions")
            probs, raw[key] = self._ask(state, q)
            answers[key] = generative.answer(probs)
        return {"model": self.model, "answers": answers}, raw
