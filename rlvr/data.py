"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from rlvr.prompting import prompt_hash

_ASCII_INT_RE = re.compile(r"^-?[0-9]+$")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and expect_operand:
            j = i + 1
            if j < n and "0" <= expr[j] <= "9":
                while j < n and "0" <= expr[j] <= "9":
                    j += 1
                tokens.append(("NUM", expr[i:j]))
                i = j
                expect_operand = False
                continue
            raise ValueError(f"Invalid unary '-' in expression: {expr!r}")
        if "0" <= ch <= "9":
            if not expect_operand:
                raise ValueError(f"Unexpected number in expression: {expr!r}")
            j = i
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("NUM", expr[i:j]))
            i = j
            expect_operand = False
            continue
        if ch == "(":
            if not expect_operand:
                raise ValueError(f"Unexpected '(' in expression: {expr!r}")
            tokens.append(("LPAREN", "("))
            i += 1
            expect_operand = True
            continue
        if ch == ")":
            if expect_operand:
                raise ValueError(f"Unexpected ')' in expression: {expr!r}")
            tokens.append(("RPAREN", ")"))
            i += 1
            expect_operand = False
            continue
        if ch in "+-*":
            if expect_operand:
                raise ValueError(f"Unexpected operator {ch!r} in expression: {expr!r}")
            tokens.append(("OP", ch))
            i += 1
            expect_operand = True
            continue
        raise ValueError(f"Unsupported character {ch!r} in expression: {expr!r}")
    if not tokens or expect_operand:
        raise ValueError(f"Incomplete expression: {expr!r}")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Return canonical parenthesized string representation for an integer arithmetic expression."""
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")
    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_add() -> str:
        nonlocal pos
        left = parse_mul()
        while pos < len(tokens) and tokens[pos] in (("OP", "+"), ("OP", "-")):
            op = tokens[pos][1]
            pos += 1
            right = parse_mul()
            if op == "+" and right < left:
                left, right = right, left
            left = f"({left}{op}{right})"
        return left

    def parse_mul() -> str:
        nonlocal pos
        left = parse_atom()
        while pos < len(tokens) and tokens[pos] == ("OP", "*"):
            pos += 1
            right = parse_atom()
            if right < left:
                left, right = right, left
            left = f"({left}*{right})"
        return left

    def parse_atom() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"Unexpected end of expression: {expr!r}")
        kind, val = tokens[pos]
        if kind == "NUM":
            pos += 1
            return str(int(val))
        if kind == "LPAREN":
            pos += 1
            inner = parse_add()
            if pos >= len(tokens) or tokens[pos][0] != "RPAREN":
                raise ValueError(f"Missing closing ')' in expression: {expr!r}")
            pos += 1
            return inner
        raise ValueError(f"Unexpected token {val!r} in expression: {expr!r}")

    result = parse_add()
    if pos != len(tokens):
        raise ValueError(f"Trailing tokens in expression: {expr!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Split rows into train_pool, dev, heldout by family while deduplicating across all splits."""
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("Invalid rows or heldout_families container")
    heldout_set = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam:
            raise ValueError(f"Invalid heldout family: {fam!r}")
        heldout_set.add(fam)

    valid_splits = {"train_pool", "dev", "heldout"}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared: list[tuple[tuple[str, int, str], dict, str, str, str]] = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Row must be a dict")
        tid = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        orig_split = row.get("split")
        if not isinstance(tid, str) or not tid:
            raise ValueError(f"Invalid id: {tid!r}")
        if not isinstance(family, str) or not family:
            raise ValueError(f"Invalid family: {family!r}")
        if not isinstance(expr, str):
            raise ValueError(f"Invalid expr: {expr!r}")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError(f"Invalid prompt for {tid!r}")
        if orig_split not in valid_splits:
            raise ValueError(f"Invalid split {orig_split!r} for {tid!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if orig_split == "heldout":
                raise ValueError(f"Non-heldout family {family!r} cannot have split 'heldout'")
            target_split = orig_split

        fp = expr_fingerprint(expr)
        phash = prompt_hash(prompt)
        canon_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        sort_key = (tid, priority[target_split], canon_row)
        prepared.append((sort_key, row, target_split, phash, fp))

    prepared.sort(key=lambda item: item[0])

    out: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, phash, fp in prepared:
        tid = row["id"]
        if tid in seen_ids or phash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(tid)
        seen_prompts.add(phash)
        seen_fps.add(fp)
        out[target_split].append(row)

    return out


def zero_std_prob(p: float, G: int) -> float:
    """Probability that G i.i.d. Bernoulli(p) samples all yield identical rewards."""
    if not _is_finite_real(p) or not _is_int(G):
        raise ValueError("Invalid types for p or G")
    p_val = float(p)
    if not (0.0 <= p_val <= 1.0) or G < 1:
        raise ValueError("p must be in [0, 1] and G >= 1")
    if G == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Passrate row must be a dict")
        tid = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(tid, str) or not tid:
            raise ValueError(f"Invalid id: {tid!r}")
        if tid in by_id:
            raise ValueError(f"Duplicate id in passrates: {tid!r}")
        if not isinstance(family, str) or not family:
            raise ValueError(f"Invalid family for {tid!r}")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError(f"Invalid c={c!r} for {tid!r}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"Invalid n={row['n']!r} for {tid!r}")
        by_id[tid] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Select n DAPO training IDs within lo <= c <= hi, ordered closest to c=4."""
    if not (_is_int(n) and _is_int(lo) and _is_int(hi)) or not isinstance(per_family, bool):
        raise ValueError("Invalid selection parameter types")
    if n < 0 or not (0 <= lo <= hi <= 8):
        raise ValueError("Parameters out of valid bounds")

    _validate_passrates(passrates)
    if n == 0:
        return []

    eligible = sorted(
        (r for r in passrates if lo <= r["c"] <= hi),
        key=lambda r: (abs(r["c"] - 4), r["id"]),
    )
    if len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} eligible rows, need {n}")

    if not per_family:
        return [r["id"] for r in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for r in eligible:
        by_family.setdefault(r["family"], []).append(r["id"])

    selected: list[str] = []
    fams = sorted(by_family)
    cursors = {f: 0 for f in fams}
    while len(selected) < n:
        progressed = False
        for f in fams:
            idx = cursors[f]
            if idx < len(by_family[f]):
                selected.append(by_family[f][idx])
                cursors[f] = idx + 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Mean predicted zero-std probability across requested IDs at group size G."""
    if not isinstance(ids, list) or not _is_int(G) or G < 1:
        raise ValueError("Invalid ids or G")
    by_id = _validate_passrates(passrates)

    seen_req: set[str] = set()
    for tid in ids:
        if not isinstance(tid, str) or tid not in by_id or tid in seen_req:
            raise ValueError(f"Missing, invalid, or duplicate requested id: {tid!r}")
        seen_req.add(tid)

    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[tid]["c"] / 8.0, G) for tid in ids)
    return total / len(ids)
