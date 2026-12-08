"""Bonus S4: Objective variants — Dr. GRPO (mean-only advantages, fixed token denominator)
and Sequence-level Importance Sampling (GSPO-style geometric mean ratio).
"""

import math


def _check_finite(x: object, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name} must be finite real (not bool)")
    return float(x)


def dr_grpo_advantages(rewards: list[float]) -> list[float]:
    """Compute Dr. GRPO advantages: mean-centered ONLY, without std normalization.

    A_i = r_i - mean(r), removing group-level difficulty scaling bias and avoiding
    division-by-zero instability without adding an arbitrary std denominator.
    """
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards must be list of length >= 2")
    vals = [_check_finite(r, "reward") for r in rewards]
    mean = sum(vals) / len(vals)
    return [r - mean for r in vals]


def dr_grpo_aggregate_loss(
    token_losses: list[list[float]],
    masks: list[list[int]],
    max_completion_length: int,
) -> float:
    """Aggregate token losses with constant Dr. GRPO denominator `B * L_max`.

    Eliminates completion-length bias (per-sequence `1/|o_i|` weighting) while
    keeping gradient scale invariant to active token count unlike token-mean DAPO.
    """
    if type(max_completion_length) is not int or max_completion_length <= 0:
        raise ValueError("max_completion_length must be positive int")
    if not isinstance(token_losses, list) or not isinstance(masks, list) or not token_losses:
        raise ValueError("token_losses and masks must be non-empty lists")
    if len(token_losses) != len(masks):
        raise ValueError("token_losses and masks must have equal batch size")

    total_loss = 0.0
    for seq_losses, seq_mask in zip(token_losses, masks):
        if len(seq_losses) != len(seq_mask):
            raise ValueError("sequence loss and mask lengths must match")
        for loss_val, mask_val in zip(seq_losses, seq_mask):
            if type(mask_val) is not int or mask_val not in (0, 1):
                raise ValueError("mask entries must be 0 or 1")
            lv = _check_finite(loss_val, "token_loss")
            if mask_val == 1:
                total_loss += lv

    return total_loss / (len(token_losses) * max_completion_length)


def sequence_importance_ratio(
    log_probs_new: list[float],
    log_probs_old: list[float],
    mask: list[int],
) -> float:
    """Compute length-normalized sequence-level importance ratio (geometric mean).

    rho_seq = exp((1 / |y|) * sum_{t in mask} (log_pi_new(t) - log_pi_old(t))).
    """
    if not log_probs_new or len(log_probs_new) != len(log_probs_old) or len(log_probs_new) != len(mask):
        raise ValueError("log_probs_new, log_probs_old, mask must have same non-empty length")
    active = 0
    log_ratio_sum = 0.0
    for lp_new, lp_old, m in zip(log_probs_new, log_probs_old, mask):
        if type(m) is not int or m not in (0, 1):
            raise ValueError("mask entries must be 0 or 1")
        a = _check_finite(lp_new, "log_probs_new")
        b = _check_finite(lp_old, "log_probs_old")
        if m == 1:
            log_ratio_sum += a - b
            active += 1
    if active == 0:
        raise ValueError("mask must contain at least one active token")
    return math.exp(log_ratio_sum / active)
