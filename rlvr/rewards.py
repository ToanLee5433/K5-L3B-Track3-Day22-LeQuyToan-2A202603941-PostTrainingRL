"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_contents(completions) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    contents: list[str] = []
    for comp in completions:
        if not isinstance(comp, list) or len(comp) != 1 or not isinstance(comp[0], dict):
            raise ValueError("Each completion must be a single-message list")
        content = comp[0].get("content")
        if not isinstance(content, str):
            raise ValueError("Message content must be a str")
        contents.append(content)
    return contents


def _validate_id_lists(completion_ids) -> list[list[int]]:
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    for ids in completion_ids:
        if not isinstance(ids, list) or not all(_is_int(tid) and tid >= 0 for tid in ids):
            raise ValueError("Each completion_ids entry must be a list of non-negative ints")
    return completion_ids


def _collect_eos(kwargs: dict) -> set[int]:
    eos_set: set[int] = set()
    single = kwargs.get("eos_token_id")
    if single is not None:
        if not _is_int(single) or single < 0:
            raise ValueError("eos_token_id must be a non-negative int")
        eos_set.add(single)
    many = kwargs.get("eos_token_ids")
    if many is not None:
        if not isinstance(many, (list, tuple, set)):
            raise ValueError("eos_token_ids must be a sequence or set")
        for tid in many:
            if not _is_int(tid) or tid < 0:
                raise ValueError("eos_token_ids entries must be non-negative ints")
            eos_set.add(tid)
    return eos_set


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Return C1 correctness rewards (1.0 or 0.0) in batch order."""
    contents = _extract_contents(completions)
    ids_list = _validate_id_lists(completion_ids)
    if not isinstance(answer, list) or not all(isinstance(a, str) for a in answer):
        raise ValueError("answer must be a list of str")
    if not (len(contents) == len(answer) == len(ids_list)):
        raise ValueError("completions, answer, and completion_ids must have identical length")

    max_len = kwargs.get("max_len", 128)
    if not _is_int(max_len) or max_len <= 0:
        raise ValueError("max_len must be a positive int")
    eos_set = _collect_eos(kwargs)

    scores: list[float] = []
    for text, ans, ids in zip(contents, answer, ids_list):
        truncated = bool(ids) and len(ids) >= max_len and not any(tid in eos_set for tid in ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Return 0.1 if completion follows C1 format, else 0.0."""
    contents = _extract_contents(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in contents]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Compute soft overlong penalty in [0.0, -1.0] for each completion_id sequence."""
    ids_list = _validate_id_lists(completion_ids)
    if not _is_int(max_len) or max_len <= 0:
        raise ValueError("max_len must be a positive int")
    if not _is_int(cache) or not (1 <= cache <= max_len):
        raise ValueError("cache must satisfy 1 <= cache <= max_len")

    start = max_len - cache
    penalties: list[float] = []
    for ids in ids_list:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(-float(length - start) / float(cache))
    return penalties
