"""Parse raw model text into a structured answer.

The model is asked to reply with one JSON object:

    {"answer": "42.3", "abstain": false,
     "evidence": [{"series": "Revenue", "category": "2019", "value": "42.3"}]}

or, when the chart does not contain the answer:

    {"answer": null, "abstain": true, "evidence": []}

Parsing rules (version `output/v3`). v2 added the null-word rule and reports unclosed objects as
such rather than as truncated; v3 accepts a list answer, since ChartQA has list answers:
- `<think>...</think>` blocks and Markdown code fences are removed first.
- If the text contains a JSON object, the first complete one is parsed strictly. A malformed,
  inconsistent or unfinished (truncated) object is a parse failure; it is never re-read as
  free text.
- A JSON list answer (e.g. ["Gambia", "Niger"]) is written in ChartQA's list form "[Gambia, Niger]".
- When `abstain` is true, an answer written as the word "null", "none" or "n/a" (as a string) is
  read as null.
- Otherwise the text is read as a plain answer (mode `text_fallback`), with no evidence. It
  counts as an abstention when it matches a refusal phrase. This mode exists so models that
  ignore the format can still be scored; its use is counted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from groundedqa.schema import Evidence

OUTPUT_FORMAT = "output/v3"

_NULL_WORDS = {"null", "none", "n/a"}

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_REFUSAL = re.compile(
    r"\b(not (shown|present|available|provided|included|given|visible|displayed)"
    r"|cannot be (determined|answered|found)|can ?not (determine|answer|tell)"
    r"|no (data|information) (is )?(available|shown|provided)|does not (show|contain|include)"
    r"|doesn't (show|contain|include)|unanswerable|insufficient information)\b",
    re.IGNORECASE,
)


@dataclass
class Parsed:
    parse_ok: bool
    mode: str  # json | text_fallback | none
    answer: str | None = None
    abstain: bool = False
    evidence: list[Evidence] = field(default_factory=list)
    error: str | None = None
    match: bool | None = None  # prompt/v5's own check: does the chart show what is asked?


def _first_json_object(text: str) -> tuple[str | None, bool]:
    """Find the first {...} span, respecting strings and escapes.

    Returns (span, complete). If the first object is never closed, the output was cut off, and
    (None, False) is returned rather than an inner object.
    """
    start = text.find("{")
    if start == -1:
        return None, True
    depth, in_str, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1], True
    return None, False


def _scalar(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, float, str)):
        return str(value).strip()
    raise ValueError(f"expected a string or number, got {type(value).__name__}")


def _from_json(obj: dict) -> Parsed:
    if not isinstance(obj, dict):
        return Parsed(False, "json", error="top-level JSON is not an object")
    try:
        raw_answer = obj.get("answer")
        if isinstance(raw_answer, list):
            answer = "[" + ", ".join(_scalar(v) or "" for v in raw_answer) + "]"
        else:
            answer = _scalar(raw_answer)
        abstain = obj.get("abstain")
        if not isinstance(abstain, bool):
            raise ValueError("'abstain' must be true or false")
        if abstain and answer is not None and answer.lower() in _NULL_WORDS:
            answer = None
        raw_evidence = obj.get("evidence", [])
        if not isinstance(raw_evidence, list):
            raise ValueError("'evidence' must be a list")
        evidence = []
        for item in raw_evidence:
            if not isinstance(item, dict):
                raise ValueError("each evidence item must be an object")
            category, value = _scalar(item.get("category")), _scalar(item.get("value"))
            if not category or value is None or value == "":
                raise ValueError("evidence items need 'category' and 'value'")
            evidence.append(Evidence(_scalar(item.get("series")) or "", category, value))
    except ValueError as e:
        return Parsed(False, "json", error=str(e))

    if abstain and (answer or evidence):
        return Parsed(False, "json", error="abstain is true but an answer or evidence is given")
    if not abstain and not answer:
        return Parsed(False, "json", error="abstain is false but the answer is empty")
    # prompt/v5 replies state "match" before deciding; keep it so the decision can be compared
    # with the model's own check. Other prompts do not write it.
    match = obj.get("match") if isinstance(obj.get("match"), bool) else None
    return Parsed(
        True, "json", answer=answer or None, abstain=abstain, evidence=evidence, match=match
    )


def parse_output(raw: str) -> Parsed:
    text = _THINK.sub("", raw or "")
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    text = text.strip()
    if not text:
        return Parsed(False, "none", error="empty output")

    span, complete = _first_json_object(text)
    if not complete:
        return Parsed(False, "json", error="unclosed JSON object (malformed or truncated)")
    if span is not None:
        try:
            return _from_json(json.loads(span))
        except json.JSONDecodeError as e:
            return Parsed(False, "json", error=f"invalid JSON: {e.msg}")
    if _REFUSAL.search(text):
        return Parsed(True, "text_fallback", answer=None, abstain=True)
    answer = text.splitlines()[0].strip()
    return Parsed(True, "text_fallback", answer=answer, abstain=False)
