"""Scalar exercises for grouped policy objectives."""

import math


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Compute group-centered advantages and fraction of zero-std groups."""
    if not isinstance(rewards, list) or not all(_is_finite_real(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if not _is_int(G) or G <= 0:
        raise ValueError("G must be a positive int")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be divisible by G")
    if scale not in {"group", "batch", "none"}:
        raise ValueError(f"Unsupported scale: {scale!r}")
    if not _is_finite_real(eps) or float(eps) < 0.0:
        raise ValueError("eps must be finite and non-negative")

    if not rewards:
        return [], 0.0

    vals = [float(r) for r in rewards]
    eps_val = float(eps)
    batch_std = _sample_std(vals) if scale == "batch" else 0.0

    advantages: list[float] = []
    zero_groups = 0
    num_groups = len(vals) // G
    for i in range(0, len(vals), G):
        group = vals[i : i + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        stat_std = batch_std if scale == "batch" else std_g
        if stat_std <= 1e-8:
            zero_groups += 1
        denom = 1.0 if scale == "none" else (stat_std + eps_val)
        for r in group:
            advantages.append((r - mean_g) / denom if denom != 0.0 else 0.0)

    return advantages, zero_groups / num_groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Compute PPO/GRPO/DAPO clipped surrogate loss for a single token."""
    if not _is_finite_real(ratio) or float(ratio) < 0.0:
        raise ValueError("ratio must be finite and non-negative")
    if not _is_finite_real(adv):
        raise ValueError("adv must be finite")
    if not _is_finite_real(eps_low) or float(eps_low) < 0.0:
        raise ValueError("eps_low must be finite and non-negative")
    if eps_high is not None and (not _is_finite_real(eps_high) or float(eps_high) < 0.0):
        raise ValueError("eps_high must be finite and non-negative")

    r_val = float(ratio)
    a_val = float(adv)
    lo = 1.0 - float(eps_low)
    hi = 1.0 + (float(eps_low) if eps_high is None else float(eps_high))
    clipped = min(max(r_val, lo), hi)
    return -min(r_val * a_val, clipped * a_val)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Aggregate masked per-token losses via sequence-mean (grpo) or token-mean (dapo)."""
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if loss_type not in {"grpo", "dapo"}:
        raise ValueError(f"Unsupported loss_type: {loss_type!r}")

    for row_l, row_m in zip(per_token, mask):
        if not isinstance(row_l, list) or not isinstance(row_m, list) or len(row_l) != len(row_m):
            raise ValueError("Each row in per_token and mask must be lists of equal length")
        if not all(_is_finite_real(x) for x in row_l):
            raise ValueError("Token losses must be finite numbers")
        if not all(_is_int(m) and m in (0, 1) for m in row_m):
            raise ValueError("Mask entries must be ints 0 or 1")

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        seq_means: list[float] = []
        for row_l, row_m in zip(per_token, mask):
            kept = [float(x) for x, m in zip(row_l, row_m) if m == 1]
            seq_means.append(sum(kept) / len(kept) if kept else 0.0)
        return sum(seq_means) / len(seq_means)

    total_loss = 0.0
    total_tokens = 0
    for row_l, row_m in zip(per_token, mask):
        for x, m in zip(row_l, row_m):
            if m == 1:
                total_loss += float(x)
                total_tokens += 1
    return total_loss / total_tokens if total_tokens else 0.0
