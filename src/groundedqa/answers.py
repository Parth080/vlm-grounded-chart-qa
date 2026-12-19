"""Answer matching.

Two versioned metrics:

`chartqa_relaxed/v1` is the standard ChartQA relaxed accuracy (as in Pix2Struct and later
work), kept as-is so results compare with published numbers: a numeric answer is correct
within 5% relative error of the target; anything else must match exactly, ignoring case. Its
known quirks are kept on purpose: "45%" is read as 0.45, commas make a number non-numeric, a
target of 0 falls back to string comparison, and years get the 5% tolerance (2020 counts as a
correct answer for 2019). Both strings are stripped of surrounding whitespace first.

`relaxed_norm/v1` applies the documented normalization below before the same 5% rule, so that
formatting differences are not counted as wrong reads:
- lowercase, collapse whitespace, drop a trailing period;
- numbers: drop thousands separators, currency symbols ($ € £) and a trailing %; a target of
  0 requires an exact 0;
- years (a whole-number target from 1800 to 2100, written without a decimal point or %) must
  match exactly;
- yes/no answers must match exactly;
- list answers ("[a, b]") match when both sides have the same items in any order, each item
  compared with the same rules.
"""

from __future__ import annotations

import re

RELATIVE_TOLERANCE = 0.05
CHARTQA_RELAXED = "chartqa_relaxed/v1"
RELAXED_NORM = "relaxed_norm/v1"


def _reference_float(text: str) -> float | None:
    try:
        if text.endswith("%"):
            return float(text.rstrip("%")) / 100.0
        return float(text)
    except ValueError:
        return None


def chartqa_relaxed(prediction: str, target: str) -> bool:
    """Standard ChartQA relaxed correctness (reference behavior, including its quirks)."""
    prediction, target = prediction.strip(), target.strip()
    p, t = _reference_float(prediction), _reference_float(target)
    if p is not None and t:
        return abs(p - t) / abs(t) <= RELATIVE_TOLERANCE
    return prediction.lower() == target.lower()


_NUMBER = re.compile(r"^[-+]?(\d+(\.\d*)?|\.\d+)$")


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text[:-1].rstrip() if text.endswith(".") else text


def parse_number(text: str) -> float | None:
    """Parse '1,234', '$5', '45%', '-3.5' as numbers; anything else returns None."""
    t = normalize_text(text).replace(",", "").replace(" ", "")
    t = t.lstrip("$€£").rstrip("%")
    if t.startswith(("-$", "-€", "-£")):
        t = "-" + t[2:]
    return float(t) if _NUMBER.match(t) else None


def is_year(text: str) -> bool:
    t = normalize_text(text)
    return bool(re.fullmatch(r"\d{4}", t)) and 1800 <= int(t) <= 2100


def parse_list(text: str) -> list[str] | None:
    t = text.strip()
    if len(t) >= 2 and t[0] == "[" and t[-1] == "]":
        return [item.strip() for item in t[1:-1].split(",") if item.strip()]
    return None


def _item_match(prediction: str, target: str) -> bool:
    t_num, p_num = parse_number(target), parse_number(prediction)
    if t_num is not None and p_num is not None:
        if t_num == 0 or is_year(target):
            return p_num == t_num  # exact: no tolerance for zero or years
        return abs(p_num - t_num) / abs(t_num) <= RELATIVE_TOLERANCE
    return normalize_text(prediction) == normalize_text(target)


def relaxed_norm(prediction: str, target: str) -> bool:
    """Relaxed accuracy after documented normalization (see module docstring)."""
    t_list, p_list = parse_list(target), parse_list(prediction)
    if t_list is not None:
        if p_list is None or len(p_list) != len(t_list):
            return False
        remaining = list(p_list)
        for t in t_list:
            hit = next((p for p in remaining if _item_match(p, t)), None)
            if hit is None:
                return False
            remaining.remove(hit)
        return True
    return _item_match(prediction, target)


def best_match(prediction: str, targets: tuple[str, ...] | list[str], metric=relaxed_norm) -> bool:
    """True if the prediction matches any accepted answer."""
    return any(metric(prediction, t) for t in targets)
