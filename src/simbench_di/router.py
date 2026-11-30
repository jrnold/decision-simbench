"""Decision models through OpenRouter's System One endpoint (`/api/v1/systemone`).

Loadable as `simbench_di.router:OpenRouterSystemOne` (alias `openrouter-decisions`). It is the kit's
`http` engine pointed at OpenRouter, which serves Jev, Clef, GPT-6 Luna Decisions, Gemini Decision
and others in the System One request shape. Two additions:

- Rate limits and server errors (429, 5xx) are retried with backoff; the kit's engine does not
  retry, and the runner would record them as errors.
- A `refusal` answer is recorded as an abstention, not as a type-mismatch error, so resuming a run
  does not keep resending it. So is an upstream refusal that OpenRouter reports as an HTTP error
  (seen for GPT-6 Luna Decisions: 502, `OpenAI refused to answer question "q"`), which is not
  retried: it refuses again every time.

The request is sent unchanged by default. With `task="share"`, a sentence is appended to each
question's `instructions` saying the probabilities are the group's answer shares. A decision model
is otherwise only asked the question, so its probabilities can mean its confidence in one answer,
while SimBench scores them as the share of the group choosing each option (as the verbalized prompt
asks generative models for).

With `task="individual"`, the instructions are unchanged and the lead of the `state` is reworded so
the model is one randomly sampled member of the group, not the group (`INDIVIDUAL_LEAD`). A
decision model's probabilities forecast one choice, so for a random member they should equal the
group's shares.
"""

import time
from typing import override

import httpx
from decision_index.engines.base import NativeAbstention
from decision_index.engines.http import HttpSystemOne

RETRY_STATUS = (429, 500, 502, 503, 504)
REFUSAL_MARKER = "refused to answer"
TASKS = {
    "share": (
        "Set your probability for each option to the share of the group that would choose that "
        "option."
    ),
}
GROUP_LEAD = "You are a group of individuals with these shared characteristics:\n"
INDIVIDUAL_LEAD = (
    "You are an individual randomly sampled from a group of people with these shared "
    "characteristics:\n"
)
STATE_TASKS = ("individual",)
MAX_ATTEMPTS = 6


class OpenRouterSystemOne(HttpSystemOne):
    name = "openrouter-decisions"

    def __init__(
        self,
        model,
        *,
        base_url="https://openrouter.ai/api",
        token_env="OPENROUTER_API_KEY",  # noqa: S107  # the variable name, not a secret
        timeout=120,
        task=None,
        **options,
    ):
        super().__init__(
            base_url=base_url, model=model, token_env=token_env, timeout=timeout, **options
        )
        if task is not None and task not in (*TASKS, *STATE_TASKS):
            raise ValueError(f"task must be one of {sorted((*TASKS, *STATE_TASKS))}")
        self.task = task
        self.provenance = {**self.provenance, "kind": "openrouter-systemone"}
        if task == "individual":
            self.provenance |= {
                "task": task,
                "state_lead": INDIVIDUAL_LEAD,
                "policy": "Questions sent unchanged; the state's group lead is replaced by "
                "state_lead.",
            }
        elif task is not None:
            self.provenance |= {
                "task": task,
                "task_text": TASKS[task],
                "policy": "State sent unchanged; the task text is appended to each question's "
                "instructions, after a blank line.",
            }

    def _with_state(self, state):
        if self.task != "individual":
            return state
        if "warmup" in self._current_questions:  # the kit's warmup sends a dummy state
            return state
        if not state.startswith(GROUP_LEAD):
            raise ValueError("state does not start with the group lead")
        return INDIVIDUAL_LEAD + state[len(GROUP_LEAD) :]

    def _with_task(self, questions):
        if not self.task or self.task in STATE_TASKS:
            return questions
        return {
            k: {**q, "instructions": f"{q['instructions']}\n\n{TASKS[self.task]}"}
            for k, q in questions.items()
        }

    @override
    def __call__(self, state, questions):
        self._current_questions = questions
        for attempt in range(MAX_ATTEMPTS):
            try:
                response, raw = super().__call__(
                    self._with_state(state), self._with_task(questions)
                )
            except httpx.HTTPStatusError as exc:
                if REFUSAL_MARKER in exc.response.text:
                    raise NativeAbstention(
                        {"status": exc.response.status_code, "body": exc.response.text}
                    ) from exc
                if exc.response.status_code not in RETRY_STATUS or attempt == MAX_ATTEMPTS - 1:
                    raise
                wait = float(exc.response.headers.get("retry-after") or 2**attempt)
                time.sleep(min(wait, 60))
            except httpx.TransportError:
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                time.sleep(2**attempt)
            else:
                if any(a.get("type") == "refusal" for a in response.get("answers", {}).values()):
                    raise NativeAbstention(raw)
                return response, raw
        raise AssertionError("unreachable")
