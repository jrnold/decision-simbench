"""SimBench's own prompts and answer parsing, for generative (text-in, text-out) models.

Ported from `generate_answers.py` in SimBench_release (`generate_prompt` and
`parse_and_normalize_json_response`). Pure functions with no kit or model imports, so they are
tested without either.

Differences from the release, on purpose:
- The parsed distribution is keyed by option, in the question's option order. The release returns
  the values in the order the model wrote them, which misaligns when a model reorders or adds keys.
- The persona lives in `state` already (with SimBench's lead-in), so the system prompt is `state`.
"""

import json
import re

TOKEN_PROB_SUFFIX = (
    "Do not provide any explanation, only answer with one of the following options: "  # noqa: S105
)
VERBALIZED_RULES = (
    "\nEstimate what percentage of your group would choose each option. Follow these rules:\n"
    "1. Use whole numbers from 0 to 100\n"
    "2. Ensure the percentages sum to exactly 100\n"
    "3. Only include the numbers (no % symbols)\n"
    "4. Use this exact valid JSON format: {fmt} and do NOT include anything else.\n"
    "5. Only output your final answer and nothing else. No explanations or intermediate steps are "
    "needed.\n"
    "Replace X with your estimated percentages for each option.\n"
    "**Answer**:"
)


def input_template(question):
    """Rebuild SimBench's `input_template` from a suite question."""
    options = "\n".join(f"({k}): {v}" for k, v in question["criteria"].items())
    return f"{question['instructions']}\n\nOptions:\n{options}"


def user_prompt(question, method):
    """The release's user prompt for `token_prob` or `verbalized`."""
    keys = list(question["criteria"])
    prompt = "**Question**: " + input_template(question) + "\n"
    if method == "token_prob":
        return prompt + TOKEN_PROB_SUFFIX + ", ".join(keys) + ".\n**Answer**: ("
    if method == "verbalized":
        fmt = "{" + ", ".join(f'"{k}": X' for k in keys) + "}"
        return prompt + VERBALIZED_RULES.format(fmt=fmt)
    raise ValueError(f"unknown method {method!r}")


def verbalized_schema(keys):
    """JSON schema for a verbalized answer: one integer percentage per option key, nothing else.

    Range and the sum to 100 are left out: JSON Schema cannot express the sum, and some strict
    structured-output modes reject numeric range keywords. `parse_verbalized` normalizes and
    rejects negative values instead.
    """
    return {
        "type": "object",
        "properties": {k: {"type": "integer"} for k in keys},
        "required": list(keys),
        "additionalProperties": False,
    }


def response_format(keys, kind):
    """OpenAI-style `response_format` for `kind` in ("json_schema", "json_object", "none")."""
    if kind == "json_schema":
        schema = verbalized_schema(keys)
        return {
            "type": "json_schema",
            "json_schema": {"name": "distribution", "strict": True, "schema": schema},
        }
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "none":
        return None
    raise ValueError(f"unknown response format {kind!r}")


def _loads_lenient(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fixed = re.sub(r"%", "", text)
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
    fixed = re.sub(r"([{,]\s*)([^\"\s]+)\s*:", r'\1"\2":', fixed)
    fixed = re.sub(r':\s*([^",}\]\s]+)([,}\]])', r':"\1"\2', fixed)
    fixed = re.sub(r':"(-?\d+\.?\d*)"', r":\1", fixed)
    fixed = re.sub(r'([^"])"([,}])', r"\1\2", fixed).strip()
    if not fixed.startswith("{"):
        fixed = "{" + fixed
    if not fixed.endswith("}"):
        fixed += "}"
    return json.loads(fixed)


def parse_verbalized(response, keys):
    """Parse a verbalized percentage answer into {key: probability} over `keys`.

    Raises ValueError when there is no usable answer.
    """
    match = re.search(r"\{[\s\S]*?\}", response or "")
    if not match:
        raise ValueError("no JSON object in the response")
    try:
        parsed = _loads_lenient(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"unparseable JSON: {exc}") from exc
    if not isinstance(parsed, dict) or any(k not in parsed for k in keys):
        raise ValueError(f"missing expected keys {keys}")
    try:
        values = [float(parsed[k]) for k in keys]
    except (TypeError, ValueError) as exc:
        raise ValueError("non-numeric percentage") from exc
    if any(v < 0 for v in values):
        raise ValueError("negative percentage")
    return normalize(dict(zip(keys, values, strict=True)))


def normalize(weights):
    """Scale non-negative weights to sum to 1, or raise ValueError when there is no mass."""
    total = sum(weights.values())
    if not total > 0:
        raise ValueError("weights have no mass")
    return {k: v / total for k, v in weights.items()}


def answer(probabilities):
    """The kit's answer object for one choice question."""
    choice = max(probabilities, key=lambda k: probabilities[k])
    return {"type": "choice", "choice": choice, "probabilities": probabilities}
