"""Pytest suite verifying hand-worked numerical examples for Bonus S4 (Dr. GRPO & GSPO ratio)."""

from pathlib import Path
import math
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dr_grpo import dr_grpo_advantages, dr_grpo_aggregate_loss, sequence_importance_ratio
from rlvr.objectives import aggregate_loss, group_advantages


def test_dr_grpo_advantages_remove_std_scaling():
    # Group A: [1, 0, 0, 0] -> mean=0.25, sample_std=0.50 -> GRPO advantage ~ +1.50
    # Group B: [1, 1, 0, 0] -> mean=0.50, sample_std=sqrt(1/3)~0.577 -> GRPO advantage ~ +0.866
    # Under Dr. GRPO, advantages are purely centered (+0.75 vs +0.50), unscaled by group std.
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 0.0]) == pytest.approx([0.75, -0.25, -0.25, -0.25])
    assert dr_grpo_advantages([1.0, 1.0, 0.0, 0.0]) == pytest.approx([0.5, 0.5, -0.5, -0.5])
    grpo_a = group_advantages([1.0, 0.0, 0.0, 0.0], 4)
    grpo_b = group_advantages([1.0, 1.0, 0.0, 0.0], 4)
    assert grpo_a[0][0] > 1.49 and grpo_b[0][0] < 0.90


def test_dr_grpo_vs_grpo_vs_dapo_hand_worked_loss():
    # Hand-worked example:
    # B = 2 completions, L_max = 4
    # Seq 1 (short, 2 active tokens): losses = [2.0, 2.0, 0.0, 0.0], mask = [1, 1, 0, 0] -> sum = 4.0, mean = 2.0
    # Seq 2 (long,  4 active tokens): losses = [2.0, 2.0, 2.0, 2.0], mask = [1, 1, 1, 1] -> sum = 8.0, mean = 2.0
    losses = [[2.0, 2.0, 99.0, 99.0], [2.0, 2.0, 2.0, 2.0]]
    masks = [[1, 1, 0, 0], [1, 1, 1, 1]]

    # GRPO averages sequence means: (4/2 + 8/4) / 2 = (2.0 + 2.0) / 2 = 2.0 (short token weight 1/4, long token weight 1/8)
    assert aggregate_loss(losses, masks, "grpo") == pytest.approx(2.0)
    # DAPO divides by active tokens (2 + 4 = 6): (4 + 8) / 6 = 2.0 (equal token weight 1/6)
    assert aggregate_loss(losses, masks, "dapo") == pytest.approx(2.0)
    # Dr. GRPO divides by fixed B * L_max = 2 * 4 = 8: (4 + 8) / 8 = 1.5
    assert dr_grpo_aggregate_loss(losses, masks, max_completion_length=4) == pytest.approx(1.5)

    # Now vary per-token loss on Seq 2 to demonstrate equal token gradient & constant scale:
    losses_asym = [[4.0, 4.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]
    # GRPO: (4.0 + 1.0) / 2 = 2.5
    assert aggregate_loss(losses_asym, masks, "grpo") == pytest.approx(2.5)
    # DAPO: (8 + 4) / 6 = 2.0
    assert aggregate_loss(losses_asym, masks, "dapo") == pytest.approx(2.0)
    # Dr. GRPO: (8 + 4) / 8 = 1.5
    assert dr_grpo_aggregate_loss(losses_asym, masks, max_completion_length=4) == pytest.approx(1.5)


def test_sequence_importance_ratio_geometric_mean():
    # Active tokens: log ratios +0.2 and -0.4 -> average = -0.1 -> exp(-0.1)
    ratio = sequence_importance_ratio(
        log_probs_new=[-1.0, -2.0, -5.0],
        log_probs_old=[-1.2, -1.6, -1.0],
        mask=[1, 1, 0],
    )
    assert ratio == pytest.approx(math.exp(-0.1))
