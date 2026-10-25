"""Non-neural baselines — prevalence, and four co-occurrence variants.

Definitions follow the manuscript's Methods.

All baselines share an interface:

    bl = SomeBaseline()
    bl.fit(communities, n_motus)              # offline precompute
    scores = bl.score_community(c, candidates)  # one community vs candidates

``communities`` is a list of (motu_idx LongTensor, abundance FloatTensor)
tuples — the same shape the CommunityDataset uses. Only the motu_idx set of each
community is consulted (binary presence over the membership threshold).



The baselines are designed to be cheap on the training set (one fit
pass) and cheap per query (one indexed gather). The dense co-occurrence
matrix is fine at the 19,013 mOTU scale (≈1.4 GB float32) and trivial
for tests on the synthetic 15-30 mOTU mock dataset.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


CommunityList = Sequence[tuple[torch.Tensor, torch.Tensor]]


# ════════════════════════════════════════════════════════════════════════
# Helper: fit a binary presence matrix once
# ════════════════════════════════════════════════════════════════════════

def _build_presence_matrix(communities: CommunityList, n_motus: int) -> torch.Tensor:
    """Return a [n_samples, n_motus] dense bool tensor: True = present."""
    n_samples = len(communities)
    P = torch.zeros(n_samples, n_motus, dtype=torch.bool)
    for s, (motu_idx, _ab) in enumerate(communities):
        P[s, motu_idx] = True
    return P


# ════════════════════════════════════════════════════════════════════════
# Prevalence
# ════════════════════════════════════════════════════════════════════════

@dataclass
class Prevalence:
    """Prevalence baseline (§5.1).

    Score(m, C) = global prevalence of m, ignoring community context entirely.
    """
    prevalence: torch.Tensor | None = None

    def fit(self, communities: CommunityList, n_motus: int) -> "Prevalence":
        P = _build_presence_matrix(communities, n_motus)
        self.prevalence = P.to(torch.float32).mean(dim=0)
        return self

    def score_community(
        self, community_motu_idx: torch.Tensor, candidates: torch.Tensor,
    ) -> torch.Tensor:
        if self.prevalence is None:
            raise RuntimeError("Prevalence.fit() not called")
        return self.prevalence[candidates]


# ════════════════════════════════════════════════════════════════════════
# Co-occurrence family — all share the support-matrix infrastructure.
# Overlap of SAMPLES, never of genes.
# ════════════════════════════════════════════════════════════════════════

@dataclass
class _CooccurrenceSupport:
    """Cached intermediates: presence matrix, prevalence, intersection counts.

    All four co-occurrence variants are scoring functions on top of these.
    """
    presence:        torch.Tensor   # [n_samples, n_motus] bool
    prevalence_count:torch.Tensor   # [n_motus] long  — |S_i|
    intersect:       torch.Tensor   # [n_motus, n_motus] long — |S_i ∩ S_j|

    @classmethod
    def fit(cls, communities: CommunityList, n_motus: int) -> "_CooccurrenceSupport":
        P = _build_presence_matrix(communities, n_motus)
        Pf = P.to(torch.float32)
        prev_count = P.sum(dim=0).to(torch.long)
        intersect = (Pf.T @ Pf).to(torch.long)
        return cls(presence=P, prevalence_count=prev_count, intersect=intersect)

    def union(self, i: int | torch.Tensor, j: int | torch.Tensor) -> torch.Tensor:
        """|S_i ∪ S_j| = |S_i| + |S_j| - |S_i ∩ S_j|."""
        return self.prevalence_count[i] + self.prevalence_count[j] - self.intersect[i, j]


def _safe_div(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.where(b > 0, a.to(torch.float32) / b.to(torch.float32),
                       torch.zeros_like(a, dtype=torch.float32))


@dataclass
class CooccurrenceCommunityAverage:
    """§5.2 (a): score(m, C) = mean_i J(m, i) over i in C."""
    support: _CooccurrenceSupport | None = None

    def fit(self, communities: CommunityList, n_motus: int) -> "CooccurrenceCommunityAverage":
        self.support = _CooccurrenceSupport.fit(communities, n_motus)
        return self

    def score_community(
        self, community_motu_idx: torch.Tensor, candidates: torch.Tensor,
    ) -> torch.Tensor:
        s = self.support; assert s is not None
        c = community_motu_idx
        if c.numel() == 0:
            return torch.zeros(candidates.numel(), dtype=torch.float32)
        # J[m, i] = intersect[m, i] / union[m, i]
        inter = s.intersect[candidates][:, c]                        # [|cands|, |C|]
        union = (s.prevalence_count[candidates].unsqueeze(1)
                 + s.prevalence_count[c].unsqueeze(0)
                 - inter)
        J = _safe_div(inter, union)
        return J.mean(dim=1)


@dataclass
class CooccurrencePrevalenceWeighted:
    """§5.2 (b): score(m, C) = mean_i J(m,i) · (1/P(m) + 1/P(i))."""
    support: _CooccurrenceSupport | None = None
    n_samples: int = 0

    def fit(self, communities: CommunityList, n_motus: int) -> "CooccurrencePrevalenceWeighted":
        self.support = _CooccurrenceSupport.fit(communities, n_motus)
        self.n_samples = len(communities)
        return self

    def score_community(self, community_motu_idx, candidates):
        s = self.support; assert s is not None
        c = community_motu_idx
        if c.numel() == 0:
            return torch.zeros(candidates.numel(), dtype=torch.float32)
        inter = s.intersect[candidates][:, c]
        union = (s.prevalence_count[candidates].unsqueeze(1)
                 + s.prevalence_count[c].unsqueeze(0)
                 - inter)
        J = _safe_div(inter, union)
        # Inverse prevalence in [0, 1] form: 1 / (count / n_samples).
        N = max(self.n_samples, 1)
        inv_p_m = N / s.prevalence_count[candidates].clamp(min=1).to(torch.float32)
        inv_p_i = N / s.prevalence_count[c].clamp(min=1).to(torch.float32)
        weight = inv_p_m.unsqueeze(1) + inv_p_i.unsqueeze(0)
        return (J * weight).mean(dim=1)


@dataclass
class CooccurrenceConditional:
    """§5.2 (c): score(m, C) = mean_i P(m | i) = mean_i |S_m ∩ S_i| / |S_i|."""
    support: _CooccurrenceSupport | None = None

    def fit(self, communities: CommunityList, n_motus: int) -> "CooccurrenceConditional":
        self.support = _CooccurrenceSupport.fit(communities, n_motus)
        return self

    def score_community(self, community_motu_idx, candidates):
        s = self.support; assert s is not None
        c = community_motu_idx
        if c.numel() == 0:
            return torch.zeros(candidates.numel(), dtype=torch.float32)
        inter = s.intersect[candidates][:, c]
        denom = s.prevalence_count[c].unsqueeze(0).expand_as(inter)
        cp = _safe_div(inter, denom)
        return cp.mean(dim=1)


@dataclass
class CooccurrencePooled:
    """§5.2 (d): score(m, C) = |S_m ∩ S_C| / |S_m ∪ S_C|, S_C = ∪_i S_i."""
    support: _CooccurrenceSupport | None = None

    def fit(self, communities: CommunityList, n_motus: int) -> "CooccurrencePooled":
        self.support = _CooccurrenceSupport.fit(communities, n_motus)
        return self

    def score_community(self, community_motu_idx, candidates):
        s = self.support; assert s is not None
        c = community_motu_idx
        n_samples = s.presence.shape[0]
        if c.numel() == 0:
            return torch.zeros(candidates.numel(), dtype=torch.float32)
        # S_C  = OR over the columns indexed by c of the presence matrix.
        S_C = s.presence[:, c].any(dim=1)                            # [n_samples] bool
        # |S_m ∩ S_C|, |S_m ∪ S_C| per candidate.
        S_m = s.presence[:, candidates].to(torch.float32)            # [n_samples, |cands|]
        inter = (S_m * S_C.to(torch.float32).unsqueeze(1)).sum(dim=0)
        m_count = S_m.sum(dim=0)
        c_count = S_C.sum().item()
        union = m_count + c_count - inter
        return _safe_div(inter, union)


# ════════════════════════════════════════════════════════════════════════
# Default registry — useful for the eval driver
# ════════════════════════════════════════════════════════════════════════

#: Renamed 2026-08-21, because the old names meant two unrelated things at once:
#: co-occurrence over SAMPLES here, and gene-content similarity over KOs in the R1
#: controls. Those are the two things the paper exists to tell apart, so the word now
#: survives only where a real gene-content index is computed.
#:
#: No alias: an alias keeps the ambiguous name alive and importable, which is how it comes
#: back. A missing name that says what to use instead is better than a working one that lies.
_RENAMED = {
    "JaccardBasic":                 "CooccurrenceCommunityAverage",
    "JaccardPrevalenceConditioned": "CooccurrencePrevalenceWeighted",
    "JaccardConditionalProb":       "CooccurrenceConditional",
    "JaccardHigherOrder":           "CooccurrencePooled",
    "_JaccardSupport":              "_CooccurrenceSupport",
}


def __getattr__(name: str):
    if name in _RENAMED:
        raise AttributeError(
            f"core.baselines.{name} was renamed to {_RENAMED[name]} on 2026-08-21. "
            f"It scores co-occurrence over SAMPLES; 'Jaccard' now means gene-content "
            f"similarity over KOs and nothing else.")
    raise AttributeError(f"module 'core.baselines' has no attribute {name!r}")


def all_baselines() -> dict:
    """Return a fresh, unfitted baseline of each kind keyed by short name.

    The eval driver fits each on the training fold once, then scores per
    held-out community.
    """
    return {
        "prevalence":           Prevalence(),
        "cooccurrence_community_average":        CooccurrenceCommunityAverage(),
        "cooccurrence_prevalence_weighted":    CooccurrencePrevalenceWeighted(),
        "cooccurrence_conditional":     CooccurrenceConditional(),
        "cooccurrence_pooled": CooccurrencePooled(),
    }
