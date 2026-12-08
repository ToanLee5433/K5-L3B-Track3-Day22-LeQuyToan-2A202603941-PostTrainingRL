"""Integer and final-line verifiers."""

import re

_CANON_INT_RE = re.compile(r"^(?:0|-?[1-9][0-9]*)$")
_FINAL_LINE_RE = re.compile(r"^Đáp số: (0|-?[1-9][0-9]*)$")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Verify contract C0: exact canonical ASCII integer after stripping outer whitespace."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if _CANON_INT_RE.fullmatch(answer) is None:
        return 0.0
    s = text.strip()
    if _CANON_INT_RE.fullmatch(s) is None:
        return 0.0
    return 1.0 if s == answer else 0.0


def parse_final_line(text: str) -> int | None:
    """Parse contract C1: unique 'Đáp số:' line at end with canonical ASCII integer."""
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None

    label_lines = sum(1 for ln in lines if ln.lstrip().startswith("Đáp số:"))
    if label_lines != 1:
        return None

    m = _FINAL_LINE_RE.fullmatch(lines[-1])
    if m is None:
        return None
    return int(m.group(1))


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Verify contract C1: matches parse_final_line == int(answer) and not truncated."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANON_INT_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_final_line(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Return True iff raw completion reached max_len without generating eos_token_id."""
    if not isinstance(completion_ids, list) or not all(_is_int(tid) and tid >= 0 for tid in completion_ids):
        raise ValueError("completion_ids must be a list of non-negative ints")
    if not _is_int(eos_token_id) or eos_token_id < 0:
        raise ValueError("eos_token_id must be a non-negative int")
    if not _is_int(max_len) or max_len <= 0:
        raise ValueError("max_len must be a positive int")
    if not completion_ids:
        return False
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
