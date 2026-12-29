import json
import math
import re

TURN = re.compile(r"\s*<think>(.*?)</think>\s*<(tool|answer)>(.*?)</\2>\s*", re.DOTALL)
NUMBER = re.compile(
    r"\$?\s*[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)"
)
TAG = re.compile(r"</?(?:tool|answer|think|obs)>")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _invalid(value):
    raise ValueError(value)


def _finite(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError
    return x


def parse_turn(text):
    if "<tool>" in text and "<answer>" in text:
        return {"error": "both_actions"}
    m = TURN.fullmatch(text)
    if not m or not m[1].strip() or TAG.search(m[1]) or TAG.search(m[3]):
        return {"error": "missing_or_invalid_tags"}
    action = {"think": m[1].strip(), "kind": m[2]}
    body = m[3].strip()
    if m[2] == "answer":
        if not NUMBER.fullmatch(body):
            return {"error": "invalid_number"}
        value = float(body.replace(",", "").replace("$", "").strip())
        return (
            dict(action, value=value)
            if math.isfinite(value)
            else {"error": "invalid_number"}
        )
    try:
        call = json.loads(
            body,
            object_pairs_hook=_unique,
            parse_constant=_invalid,
            parse_float=_finite,
        )
    except (ValueError, RecursionError):
        return {"error": "malformed_json"}
    if (
        not isinstance(call, dict)
        or set(call) != {"name", "arguments"}
        or not isinstance(call["name"], str)
        or not call["name"].strip()
        or not isinstance(call["arguments"], dict)
    ):
        return {"error": "invalid_tool_schema"}
    return dict(action, **call)
