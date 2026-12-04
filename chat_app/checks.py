"""
Answer checks for the Kenya Soil Advisor chat app.

Each check looks at a finished answer and returns an error message, or None if the
answer passes. When a check fails, the advisor sends the message back to the model
and asks for a corrected answer. Instructions ask; checks enforce.

Carried over from agent/soil_agent.py (smolagents final_answer_checks), plus a
grounding check: every number in the answer must come from a tool result or the
question, so the model cannot invent or recalculate values.
"""
import re

import pandas as pd

from soil_dss.core import THRESHOLDS

ADVICE_WORDS = re.compile(r"\b(recommend\w*|advice|advis\w*)\b", re.I)
MANAGEMENT_WORDS = re.compile(
    r"\b(lime|liming|should|fertili[sz]\w*|manage\w*|what to do|recommend\w*)\b", re.I)
PLACE_WORDS = re.compile(r"\b(near|around|within|in|at)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def _source_names():
    try:
        srcs = pd.read_csv(THRESHOLDS)["source"].dropna().unique()
    except Exception:
        return []
    # "USDA Soil Survey Manual (Soil ...)" -> "USDA Soil Survey Manual"
    return [str(x).split(" (")[0].strip() for x in srcs]


def check_not_empty(answer, question, tool_numbers):
    if not answer or len(answer.strip()) < 40:
        return "The answer must be a complete text answer."


def check_no_broken_numbers(answer, question, tool_numbers):
    bad = re.findall(r"\d\. \d", answer)
    if bad:
        return (f"Broken number(s) {bad}. Copy numbers exactly as they appear in the "
                "tool results.")


def check_no_double_full_stop(answer, question, tool_numbers):
    if re.search(r"(?<!\.)\.\.(?!\.)", answer):
        return "Double full stop '..' found. End each sentence with exactly one full stop."


def check_numbers_grounded(answer, question, tool_numbers):
    """Every number in the answer must appear in a tool result or the question."""
    allowed = set(tool_numbers)
    allowed.update(float(n) for n in NUMBER.findall(question))
    # Numbered list markers ("1.") and the year in a source citation are fine
    text = re.sub(r"(?m)^\s*\d+\.\s", "", answer)
    text = re.sub(r"\(\d{4}\)", "", text)
    stray = []
    for n in NUMBER.findall(text):
        v = float(n)
        if v in allowed or any(abs(v - a) < 1e-9 or round(a) == v or round(a, 1) == v
                               for a in allowed):
            continue
        stray.append(n)
    if stray:
        return (f"The number(s) {sorted(set(stray))} do not appear in any tool result. "
                "Use only values returned by the tools; do not estimate or recalculate.")


def check_source_attribution(answer, question, tool_numbers):
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        for src in _source_names():
            if src and src.lower() in sentence.lower() and ADVICE_WORDS.search(sentence):
                return (f"'{src}' is the source of the class ranges only, but it appears "
                        f"in a sentence about recommendations: '{sentence.strip()[:120]}'. "
                        "Cite it only next to class ranges.")


def check_no_placeholders(answer, question, tool_numbers):
    if re.search(r"not specified", answer, re.I):
        return "Remove 'not specified'; leave out details that do not apply."


def check_both_properties(answer, question, tool_numbers):
    """Management questions about a place must cover both pH and SOC."""
    if not (MANAGEMENT_WORDS.search(question) and PLACE_WORDS.search(question)):
        return None
    text = answer.lower()
    missing = [name for name, keys in [("soil pH", ("ph",)),
                                       ("soil organic carbon", ("organic carbon", "soc"))]
               if not any(re.search(rf"\b{re.escape(k)}\b", text) for k in keys)]
    if missing:
        return (f"This is a management question about a place, but the answer leaves "
                f"out {' and '.join(missing)}. Cover both pH and SOC, with the "
                "advice_text of both after 'Recommendations:'.")


# Order matters: format checks first, so the model gets the most specific message.
CHECKS = [check_not_empty, check_no_broken_numbers, check_no_double_full_stop,
          check_numbers_grounded, check_source_attribution, check_no_placeholders,
          check_both_properties]


def numbers_in(obj, out=None):
    """Collect every number (and every number written inside text) in a tool result."""
    out = set() if out is None else out
    if isinstance(obj, dict):
        for v in obj.values():
            numbers_in(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            numbers_in(v, out)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        out.update(float(n) for n in NUMBER.findall(obj))
    return out


def run_checks(answer, question, tool_numbers):
    """Return the first failing check's message, or None if the answer passes."""
    for check in CHECKS:
        msg = check(answer, question, tool_numbers)
        if msg:
            return msg
    return None
