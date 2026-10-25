"""Tests for core/masked_lm.py — InfoNCE loss + diagnostics."""
from __future__ import annotations

import math

import pytest
import torch

from core.masked_lm import (
    masked_lm_loss,
    masked_lm_loss_with_components,
    random_floor_loss,
)


# ────────────────────────────────────────────────────────────────────────
# Loss math
# ────────────────────────────────────────────────────────────────────────

def test_random_floor_matches_log_kplus1():
    """A model with constant scores everywhere produces the random-floor
    InfoNCE loss = log(K_neg + 1)."""
    for k_neg in [1, 10, 100]:
        scores = torch.zeros(4, k_neg + 1)                   # all equal
        loss = masked_lm_loss(scores).item()
        assert abs(loss - math.log(k_neg + 1)) < 1e-6, \
            f"k_neg={k_neg}: expected log({k_neg+1})={math.log(k_neg+1):.4f}, got {loss:.4f}"
        # And random_floor_loss agrees.
        assert abs(random_floor_loss(k_neg) - math.log(k_neg + 1)) < 1e-12


def test_perfect_ranking_drives_loss_to_zero():
    """Target score >> negative scores ⇒ softmax mass concentrates on
    target ⇒ loss → 0."""
    B, K_neg = 4, 100
    scores = torch.zeros(B, K_neg + 1)
    scores[:, 0] = 50.0                                       # target way above
    loss = masked_lm_loss(scores).item()
    assert loss < 1e-10, f"perfect ranking should give ~0 loss, got {loss}"


def test_reversed_ranking_gives_large_loss():
    """Target score << negative scores ⇒ softmax mass on negatives ⇒ loss large."""
    B, K_neg = 4, 100
    scores = torch.zeros(B, K_neg + 1)
    scores[:, 0] = -50.0                                      # target way below
    scores[:, 1:] = 0.0
    loss = masked_lm_loss(scores).item()
    # exp(0)*K_neg / exp(-50) ≈ huge, so loss ≈ 50 + log(K_neg)
    assert loss > 40.0, f"reversed ranking should give large loss, got {loss}"


def test_loss_gradient_flows_to_target_score():
    """Backprop through the loss should produce a negative gradient on
    the target score (we want to push it UP) and positive gradients on
    the negatives (we want to push them DOWN)."""
    scores = torch.randn(4, 6, requires_grad=True)
    loss = masked_lm_loss(scores)
    loss.backward()
    # Target column gradient should be negative on average across the batch
    # (the loss DECREASES when we push target scores UP).
    assert scores.grad[:, 0].mean().item() < 0
    # Negative columns gradient should be positive on average.
    assert scores.grad[:, 1:].mean().item() > 0
    # Per row, the gradients sum to zero (cross-entropy property).
    assert torch.allclose(scores.grad.sum(dim=1), torch.zeros(4), atol=1e-6)


def test_loss_validates_shape():
    with pytest.raises(ValueError, match=r"\[B, K_neg\+1\]"):
        masked_lm_loss(torch.zeros(5))                         # 1D
    with pytest.raises(ValueError, match=r"\[B, K_neg\+1\]"):
        masked_lm_loss(torch.zeros(2, 3, 4))                   # 3D
    with pytest.raises(ValueError, match="at least 2 columns"):
        masked_lm_loss(torch.zeros(4, 1))                      # only target, no neg


# ────────────────────────────────────────────────────────────────────────
# Diagnostic components
# ────────────────────────────────────────────────────────────────────────

def test_components_perfect_ranking_metrics():
    """When the target wins by a huge margin everywhere, Hit@1 = 1,
    margin > 0, MRR = 1, and loss → 0."""
    B, K_neg = 8, 50
    scores = torch.zeros(B, K_neg + 1)
    scores[:, 0] = 10.0
    out = masked_lm_loss_with_components(scores)
    assert out["loss"].item() < 1e-2  # 50 negs × exp(-10) ≈ 2.3e-3
    assert out["hit_at_1"].item() == 1.0
    assert out["hit_at_10"].item() == 1.0
    assert out["mrr"].item() == 1.0
    assert out["target_score"].item() == pytest.approx(10.0)
    assert out["max_neg_score"].item() == pytest.approx(0.0)
    assert out["margin"].item() == pytest.approx(10.0)


def test_components_reversed_ranking_metrics():
    """When the target loses to every negative, Hit@1 = 0 and margin < 0.

    With K_neg=50 and target below all negatives, Hit@10 also = 0
    (the target's rank is K_neg, well past 10)."""
    B, K_neg = 8, 50
    scores = torch.zeros(B, K_neg + 1)
    scores[:, 0]  = -10.0
    scores[:, 1:] = torch.linspace(1.0, K_neg, K_neg).expand(B, -1)
    out = masked_lm_loss_with_components(scores)
    assert out["hit_at_1"].item() == 0.0
    assert out["hit_at_10"].item() == 0.0
    assert out["margin"].item() < 0.0


def test_components_random_scores_metrics_have_expected_floor():
    """With i.i.d. random scores, Hit@1 ≈ 1/(K_neg+1), Hit@10 ≈ 10/(K_neg+1),
    MRR ≈ harmonic_sum(K_neg+1) / (K_neg+1). We check loose bounds with a
    fixed seed so the test is deterministic but gives a nonzero pass margin."""
    torch.manual_seed(0)
    B, K_neg = 1000, 100
    scores = torch.randn(B, K_neg + 1)
    out = masked_lm_loss_with_components(scores)
    # Hit@1 random floor ≈ 1/101 ≈ 0.99%; allow 0%–4%.
    assert 0.0 <= out["hit_at_1"].item() <= 0.04
    # Hit@10 random floor ≈ 10/101 ≈ 9.9%; allow 5%–15%.
    assert 0.05 <= out["hit_at_10"].item() <= 0.15
    # Loss with random scores is generally ABOVE log(K_neg+1) — random
    # scoring concentrates softmax mass on wrong candidates more often than
    # the uniform baseline does. Empirically ~5.1 vs floor 4.6. Allow a
    # generous bracket.
    expected_loss = math.log(K_neg + 1)
    assert expected_loss * 0.8 < out["loss"].item() < expected_loss * 1.5


def test_components_hit_at_1_counts_strict_outrank_only():
    """If a negative TIES with the target, Hit@1 still counts as a hit.
    Tie-breaking is documented as 'ties favour target'."""
    B, K_neg = 1, 5
    scores = torch.tensor([[1.0, 1.0, 0.5, 0.0, -0.5, -1.0]])
    # target == max_neg (1.0); n_above == 0 (strictly greater); hit_at_1 = 1.0
    out = masked_lm_loss_with_components(scores)
    assert out["hit_at_1"].item() == 1.0


def test_components_mrr_per_row():
    """For specific score patterns, MRR equals the analytical value."""
    # Target is RANK 1 of 4 (0 above): rr = 1/1 = 1
    # Target is RANK 2 of 4 (1 above): rr = 1/2 = 0.5
    # Target is RANK 3 of 4 (2 above): rr = 1/3
    # Target is RANK 4 of 4 (3 above): rr = 1/4
    scores = torch.tensor([
        [3.0, 2.0, 1.0, 0.0],   # target highest
        [2.0, 3.0, 1.0, 0.0],   # 1 negative above
        [1.0, 3.0, 2.0, 0.0],   # 2 above
        [0.0, 3.0, 2.0, 1.0],   # 3 above
    ])
    out = masked_lm_loss_with_components(scores)
    expected_mrr = (1.0 + 0.5 + 1.0 / 3.0 + 0.25) / 4.0
    assert abs(out["mrr"].item() - expected_mrr) < 1e-6


def test_components_margin_is_per_row_then_meaned():
    """Margin = E_b [ s_target_b − max_k s_neg_{b,k} ], not the difference
    of the batch-mean target and batch-mean max-neg."""
    # Two rows where the per-row margins are 2 and 6, mean = 4.
    scores = torch.tensor([
        [5.0, 3.0, 2.0],   # target=5, max_neg=3, margin=2
        [10.0, 4.0, 1.0],  # target=10, max_neg=4, margin=6
    ])
    out = masked_lm_loss_with_components(scores)
    assert abs(out["margin"].item() - 4.0) < 1e-6


def test_components_hit_at_10_saturates_when_k_neg_lt_10():
    """If we have fewer than 10 negatives, Hit@10 is necessarily 1.0
    for any non-trivially-bad target. Document this saturation in the
    test so we don't surprise ourselves."""
    B, K_neg = 4, 5
    scores = torch.randn(B, K_neg + 1)
    out = masked_lm_loss_with_components(scores)
    # K_neg = 5 < 10, so n_above is at most 5 < 10, so hit_at_10 == 1 always.
    assert out["hit_at_10"].item() == 1.0


def test_components_loss_matches_masked_lm_loss():
    """The two entry points must agree on the loss value."""
    torch.manual_seed(0)
    scores = torch.randn(7, 13)
    a = masked_lm_loss(scores).item()
    b = masked_lm_loss_with_components(scores)["loss"].item()
    assert abs(a - b) < 1e-9


def test_components_diagnostics_are_detached():
    """Diagnostic components should not carry gradient (they are for
    logging only; we don't want backward to accidentally route through
    them)."""
    scores = torch.randn(4, 11, requires_grad=True)
    out = masked_lm_loss_with_components(scores)
    for k in ("target_score", "max_neg_score", "margin", "hit_at_1", "hit_at_10", "mrr"):
        assert not out[k].requires_grad, f"{k} should be detached"
    # loss does require grad (it's the backprop target).
    assert out["loss"].requires_grad


def test_components_validates_shape():
    with pytest.raises(ValueError):
        masked_lm_loss_with_components(torch.zeros(5))
    with pytest.raises(ValueError, match="at least 2 columns"):
        masked_lm_loss_with_components(torch.zeros(4, 1))


def test_components_nan_scores_emit_nan_diagnostics():
    """When the model produces NaN scores (numerical blow-up), the
    diagnostic helpers must NOT report phantom-perfect Hit@1 = MRR = 1.0.

    Why this matters: NaN comparisons in torch return False, so
    ``(neg > target).sum()`` is 0 for every row when scores are NaN.
    That used to silently yield Hit@1 = 1.0 / MRR = 1.0 in the banner,
    making a NaN'd run look like it was winning. We catch this case
    explicitly and emit NaN for every diagnostic.
    """
    import math as _math
    B, K_neg = 4, 100
    scores = torch.full((B, K_neg + 1), float("nan"))
    out = masked_lm_loss_with_components(scores)
    assert _math.isnan(out["hit_at_1"].item()),         "NaN scores must NOT report phantom-perfect Hit@1=1"
    assert _math.isnan(out["hit_at_10"].item())
    assert _math.isnan(out["mrr"].item())
    assert _math.isnan(out["margin"].item())
    assert _math.isnan(out["target_score"].item())
    assert _math.isnan(out["max_neg_score"].item())


def test_components_inf_scores_emit_nan_diagnostics():
    """Inf in scores triggers the same defensive path."""
    import math as _math
    B, K_neg = 4, 5
    scores = torch.zeros(B, K_neg + 1)
    scores[0, 2] = float("inf")
    out = masked_lm_loss_with_components(scores)
    assert _math.isnan(out["hit_at_1"].item())
    assert _math.isnan(out["margin"].item())



# ────────────────────────────────────────────────────────────────────────
# Temperature (v1 retrain mechanics knob)
# ────────────────────────────────────────────────────────────────────────

def test_temperature_scales_loss():
    """masked_lm_loss(scores, tau) == cross_entropy(scores/tau)."""
    import torch.nn.functional as F
    torch.manual_seed(0)
    scores = torch.randn(8, 101)
    targets = torch.zeros(8, dtype=torch.long)
    for tau in [0.5, 1.0, 2.0]:
        got = masked_lm_loss(scores, temperature=tau).item()
        exp = F.cross_entropy(scores / tau, targets).item()
        assert abs(got - exp) < 1e-6, f"tau={tau}: {got} vs {exp}"


def test_temperature_default_is_identity():
    """tau=1.0 reproduces the original (no-temperature) loss exactly."""
    torch.manual_seed(1)
    scores = torch.randn(8, 101)
    assert abs(masked_lm_loss(scores).item()
               - masked_lm_loss(scores, temperature=1.0).item()) < 1e-9


def test_temperature_leaves_rank_diagnostics_invariant():
    """Hit@K / MRR / margin are computed on raw scores, so temperature
    must not change them (only the loss value changes)."""
    torch.manual_seed(2)
    scores = torch.randn(16, 101)
    a = masked_lm_loss_with_components(scores, temperature=1.0)
    b = masked_lm_loss_with_components(scores, temperature=0.3)
    for key in ["hit_at_1", "hit_at_10", "mrr", "margin", "target_score", "max_neg_score"]:
        assert torch.allclose(a[key], b[key]), f"{key} changed with temperature"
    assert b["loss"].item() != a["loss"].item()  # loss DOES change


def test_temperature_nonpositive_raises():
    scores = torch.randn(4, 11)
    for bad in [0.0, -1.0]:
        with pytest.raises(ValueError):
            masked_lm_loss(scores, temperature=bad)
        with pytest.raises(ValueError):
            masked_lm_loss_with_components(scores, temperature=bad)
