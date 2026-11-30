"""Engines for generative models, loadable by the kit's runner as `simbench_di.engines:<Class>`.

A decision engine (Jev and its reproductions, the kit's `transformers` engine) returns a probability
for every option in one pass. A generative model has to be asked, and SimBench has two ways:

- `VerbalizedChat`: ask a chat model for percentages as JSON (the paper's method for
  instruction-tuned models). Any OpenAI-compatible endpoint works: OpenAI, OpenRouter, vLLM, Ollama.
- `TokenProbLocal`: read the next-token probabilities of the option letters from a local causal LM
  (the paper's method for base models).

Both use SimBench's own prompts (`generative.py`), not the kit's prompt, because that is what the
published SimBench numbers use. This module needs the kit, which supplies `Engine` and
`Unsupported`.
"""

import json
import os
import urllib.error
import urllib.request
from typing import override

from decision_index.engines import (
    Engine,
    Unsupported,
)

from simbench_di import generative

TEMPERATURE_FIRST = 0.0001  # the release's first attempt; retries sample at 1
MAX_ATTEMPTS = 5
FORMATS = ("json_schema", "json_object", "none")  # tried in this order with format="auto"
FORMAT_ERROR_MARKERS = ("response_format", "json_schema", "schema", "structured output")


class FormatRejectedError(Exception):
    """The endpoint refused the requested response_format."""


class VerbalizedChat(Engine):
    name = "verbalized-chat"
    latency = (
        "Wall time of the chat completions for one request, retries included; network included."
    )

    def __init__(
        self,
        model,
        *,
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        max_tokens=250,
        format="auto",
        extra=None,
        **options,
    ):
        super().__init__(**options)
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.max_tokens = int(max_tokens)
        # Extra request fields sent as is, e.g. {"reasoning_effort": "none"} to turn thinking off.
        self.extra = dict(extra or {})
        if format != "auto" and format not in FORMATS:
            raise ValueError(f"format must be auto or one of {FORMATS}")
        # With "auto", fall back to the next format when the endpoint rejects one, and stay there.
        self.formats = list(FORMATS) if format == "auto" else [format]
        self.provenance = {
            "kind": "generative",
            "method": "verbalized",
            "model": model,
            "base_url": self.base_url,
            "format": format,
            "request_options": self.extra,
        }

    def _post(self, payload):
        # base_url is the user's own endpoint, so any scheme they pass is intended.
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if (
                exc.code in (400, 422)
                and "response_format" in payload
                and any(m in body.lower() for m in FORMAT_ERROR_MARKERS)
            ):
                raise FormatRejectedError(body[:500]) from exc
            raise

    @override
    def runtime(self):
        return {"response_format": self.formats[0]}

    def _complete(self, payload, keys):
        """One completion with the current response format, falling back when it is rejected."""
        while True:
            fmt = generative.response_format(keys, self.formats[0])
            body = {**payload, **({"response_format": fmt} if fmt else {})}
            try:
                return self._post(body)["choices"][0]["message"]["content"]
            except FormatRejectedError:
                if len(self.formats) == 1:
                    raise
                self.formats.pop(0)

    def _ask(self, state, question):
        keys = list(question["criteria"])
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": state},
                {"role": "user", "content": generative.user_prompt(question, "verbalized")},
            ],
            "max_tokens": self.max_tokens,
            **self.extra,
        }
        last = None
        for attempt in range(MAX_ATTEMPTS):
            payload["temperature"] = TEMPERATURE_FIRST if attempt == 0 else 1
            text = self._complete(payload, keys)
            try:
                return generative.parse_verbalized(text, keys), text
            except ValueError as exc:
                last = exc
        raise ValueError(f"no parseable answer in {MAX_ATTEMPTS} attempts: {last}")

    @override
    def __call__(self, state, questions):
        answers, raw = {}, {}
        for key, q in questions.items():
            if q["type"] != "choice":
                raise Unsupported("only choice questions")
            probs, raw[key] = self._ask(state, q)
            answers[key] = generative.answer(probs)
        return {"model": self.model, "answers": answers}, raw


class TokenProbLocal(Engine):
    name = "token-prob-local"
    latency = "In-process time for one forward pass per question, prompt construction included."

    def __init__(self, model, device=None, dtype="bfloat16", chat="auto", **options):
        super().__init__(**options)
        import torch  # noqa: PLC0415  # ty: ignore[import-not-found]
        from transformers import (  # noqa: PLC0415  # ty: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(model, torch_dtype=getattr(torch, dtype))
            .to(device)
            .eval()
        )
        self.chat = (
            bool(self.tokenizer.chat_template) if chat == "auto" else chat in (True, "true", "True")
        )
        self.provenance = {
            "kind": "generative",
            "method": "token_prob",
            "model": model,
            "chat_template": self.chat,
        }

    def _prompt(self, state, question):
        user = generative.user_prompt(question, "token_prob")
        if self.chat:
            return self.tokenizer.apply_chat_template(
                [{"role": "system", "content": state}, {"role": "user", "content": user}],
                tokenize=False,
            )
        return state + "\n" + user

    def _mass(self, probs, token):
        # As in the release: the probability of the letter's tokens, plus those of "_" + letter.
        enc = self.tokenizer.encode(token, add_special_tokens=False) + self.tokenizer.encode(
            "_" + token, add_special_tokens=False
        )
        return sum(probs[i].item() for i in enc)

    @override
    def __call__(self, state, questions):
        answers = {}
        for key, q in questions.items():
            if q["type"] != "choice":
                raise Unsupported("only choice questions")
            ids = self.tokenizer(
                self._prompt(state, q), return_tensors="pt", add_special_tokens=not self.chat
            ).input_ids.to(self.model.device)
            if ids.shape[-1] > getattr(self.model.config, "max_position_embeddings", 1 << 30):
                raise Unsupported("prompt longer than the context window")
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(ids).logits[0, -1], dim=-1)
            answers[key] = generative.answer(
                generative.normalize({k: self._mass(probs, k) for k in q["criteria"]})
            )
        return {"model": self.provenance["model"], "answers": answers}, None
