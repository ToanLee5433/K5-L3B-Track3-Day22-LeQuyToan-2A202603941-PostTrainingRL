"""Bonus S3: Strict JSON output verifier for net_quantity inventory tasks."""

import json


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_net_quantity_json(text: str) -> int | None:
    """Parse strict JSON object and return integer `net_quantity`, or None if invalid.

    Rejects:
    - Non-string or truncated/unparseable payloads
    - Non-object top-level JSON (arrays, primitives)
    - Duplicate keys anywhere in the JSON object
    - Missing `net_quantity` or extra keys (requires exact schema {"net_quantity": int})
    - Boolean values (`true`/`false`), floats (`42.0`), strings (`"42"`), or nulls
    """
    if not isinstance(text, str):
        raise ValueError("text must be str")
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        parsed = json.loads(stripped, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return None

    if not isinstance(parsed, dict):
        return None
    if set(parsed.keys()) != {"net_quantity"}:
        return None
    value = parsed["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_net_quantity_json(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 iff completion is non-truncated strict JSON matching integer answer."""
    if type(truncated) is not bool:
        raise ValueError("truncated must be bool")
    if not isinstance(answer, str):
        raise ValueError("answer must be str")
    try:
        target = int(answer.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer ground-truth answer: {answer!r}") from exc

    if truncated:
        return 0.0
    pred = parse_net_quantity_json(text)
    if pred is None:
        return 0.0
    return 1.0 if pred == target else 0.0
