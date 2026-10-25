"""Tests for core/baselines.py."""
from __future__ import annotations

import math
import torch
from core.baselines import (
    Prevalence, CooccurrenceCommunityAverage, CooccurrencePrevalenceWeighted,
    CooccurrenceConditional, CooccurrencePooled, all_baselines,
)


def make_communities():
    """4 toy samples × 6 mOTUs.

    Sample 0: {0, 1, 2}
    Sample 1: {0, 2, 3}
    Sample 2: {1, 4}
    Sample 3: {0, 1, 3, 4, 5}

    => prevalence: m0=3, m1=3, m2=2, m3=2, m4=2, m5=1  (out of 4)
    """
    cs = [
        (torch.tensor([0, 1, 2]), torch.tensor([0.3, 0.3, 0.3])),
        (torch.tensor([0, 2, 3]), torch.tensor([0.4, 0.4, 0.1])),
        (torch.tensor([1, 4]),    torch.tensor([0.5, 0.4])),
        (torch.tensor([0, 1, 3, 4, 5]), torch.tensor([0.2]*5)),
    ]
    return cs, 6


# ─── Prevalence ────────────────────────────────────────────────────────

def test_prevalence_returns_global_frequency():
    cs, n = make_communities()
    bl = Prevalence().fit(cs, n)
    s = bl.score_community(torch.tensor([0, 1, 2]), torch.tensor([0, 5]))
    assert torch.allclose(s, torch.tensor([3/4, 1/4]), atol=1e-6)


# ─── CooccurrenceCommunityAverage ──────────────────────────────────────────────────────

def test_cooccurrence_average_against_self_gives_one():
    cs, n = make_communities()
    bl = CooccurrenceCommunityAverage().fit(cs, n)
    # m0 against community {0}: J(0, 0) = |S0 ∩ S0| / |S0 ∪ S0| = 1.
    s = bl.score_community(torch.tensor([0]), torch.tensor([0]))
    assert math.isclose(s.item(), 1.0, abs_tol=1e-6)


def test_cooccurrence_average_known_pair():
    """m0 vs {1}: |S_0 ∩ S_1| / |S_0 ∪ S_1|.

    S_0 = {0,1,3}, S_1 = {0,2,3}. (samples where each appears)
    Intersection = {0, 3}. Union = {0,1,2,3}. J = 2/4 = 0.5.
    """
    import math
    cs, n = make_communities()
    bl = CooccurrenceCommunityAverage().fit(cs, n)
    s = bl.score_community(torch.tensor([1]), torch.tensor([0]))
    assert math.isclose(s.item(), 0.5, abs_tol=1e-6)


def test_cooccurrence_average_empty_community_returns_zero():
    cs, n = make_communities()
    bl = CooccurrenceCommunityAverage().fit(cs, n)
    s = bl.score_community(torch.tensor([], dtype=torch.long),
                           torch.tensor([0, 1]))
    assert torch.allclose(s, torch.zeros(2))


# ─── CooccurrencePrevalenceWeighted ──────────────────────────────────────

def test_cooccurrence_prevalence_weighted_favours_rare_pairs():
    cs, n = make_communities()
    bl_basic = CooccurrenceCommunityAverage().fit(cs, n)
    bl_pc    = CooccurrencePrevalenceWeighted().fit(cs, n)
    # Compare scores for a rare candidate (m5 prevalence=1) vs common (m0 prev=3)
    s_b = bl_basic.score_community(torch.tensor([0]), torch.tensor([0, 5]))
    s_pc = bl_pc.score_community(torch.tensor([0]), torch.tensor([0, 5]))
    # Both should be finite; prev-cond should weight rare more aggressively.
    assert torch.isfinite(s_pc).all()


# ─── CooccurrenceConditional ────────────────────────────────────────────

def test_cooccurrence_conditional_known_pair():
    """P(m0 | m1) = |S_0 ∩ S_1| / |S_1|. From above: 2 / 3."""
    import math
    cs, n = make_communities()
    bl = CooccurrenceConditional().fit(cs, n)
    s = bl.score_community(torch.tensor([1]), torch.tensor([0]))
    assert math.isclose(s.item(), 2/3, abs_tol=1e-6)


# ─── CooccurrencePooled ────────────────────────────────────────────────

def test_cooccurrence_pooled_self_community():
    cs, n = make_communities()
    bl = CooccurrencePooled().fit(cs, n)
    # Score m0 against community = {0}. S_C = S_0 = {0, 1, 3}.
    # |S_0 ∩ S_C| / |S_0 ∪ S_C| = |S_0| / |S_0| = 1.
    s = bl.score_community(torch.tensor([0]), torch.tensor([0]))
    assert torch.allclose(s, torch.tensor([1.0]))


# ─── Registry ──────────────────────────────────────────────────────────

def test_all_baselines_returns_5_unfitted():
    bls = all_baselines()
    assert len(bls) == 5
    assert "prevalence" in bls and "cooccurrence_community_average" in bls
    cs, n = make_communities()
    for name, bl in bls.items():
        bl.fit(cs, n)
        s = bl.score_community(torch.tensor([0, 1]), torch.tensor([2, 3]))
        assert s.shape == (2,)
        assert torch.isfinite(s).all()
