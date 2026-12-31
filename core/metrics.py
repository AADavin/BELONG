"""Ranking + classification metrics.

Definitions follow the manuscript's Methods.



All metrics are pure functions over 1-D tensors (per query / per community).
The eval driver loops them across communities and aggregates.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch


def _prepare_1d(scores: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scores = scores.detach().to(torch.float64)
    labels = labels.detach().to(torch.float64)
    if scores.dim() != 1 or labels.dim() != 1:
        raise ValueError(
            f"scores and labels must be 1-D tensors, got shapes "
            f"{tuple(scores.shape)} and {tuple(labels.shape)}"
        )
    if scores.numel() != labels.numel():
        raise ValueError(f"scores ({scores.numel()}) and labels ({labels.numel()}) length mismatch")
    return scores, labels


def _tie_group_stats(
    sorted_scores: torch.Tensor,
    sorted_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorised tie-group counts, exclusive end indices, and per-group sums."""
    _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    ends = counts.cumsum(0)
    cum_vals = sorted_values.cumsum(0)
    end_vals = cum_vals[ends - 1]
    prev_vals = torch.cat([end_vals.new_zeros(1), end_vals[:-1]])
    return counts, ends, end_vals - prev_vals


# ════════════════════════════════════════════════════════════════════════
# NDCG@K
# ════════════════════════════════════════════════════════════════════════

def ndcg_at_k(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """Normalised discounted cumulative gain at k for binary relevance.

    NDCG = DCG / IDCG, where
        DCG@k  = Σ_{i=1..k} (2^rel_i - 1) / log2(i+1)
        IDCG@k = DCG@k for the perfectly-ranked labels

    Tied scores receive the expected relevance of their tie group (exact
    average over all permutations within each tie group), so input ordering
    cannot bias constant or tied predictors. Returns NaN on non-finite
    inputs, and 0.0 when there are no positives or k == 0.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    scores, labels = _prepare_1d(scores, labels)
    if scores.numel() == 0:
        return 0.0
    if not (torch.isfinite(scores).all() and torch.isfinite(labels).all()):
        return float("nan")
    if k == 0:
        return 0.0

    k = min(k, scores.numel())
    order = torch.argsort(scores, descending=True)
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    counts, _, group_sums = _tie_group_stats(sorted_scores, sorted_labels)
    avg_labels = torch.repeat_interleave(group_sums / counts.to(torch.float64), counts)
    top_k_labels = avg_labels[:k]

    # Gains assume relevance ∈ {0, 1} so 2^rel - 1 == rel.
    discount = 1.0 / torch.log2(torch.arange(2, k + 2, dtype=torch.float64))
    dcg  = (top_k_labels * discount).sum().item()

    ideal_top_k_labels = torch.sort(labels, descending=True).values[:k]
    idcg = (ideal_top_k_labels * discount).sum().item()
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


# ════════════════════════════════════════════════════════════════════════
# Hit@K
# ════════════════════════════════════════════════════════════════════════

def hit_at_k(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """Expected probability that at least one top-k item is positive.

    Without ties this is 1.0 or 0.0. When a tie group straddles the top-k
    cutoff, returns the exact hypergeometric probability under uniform
    random tie-breaking. Returns NaN on non-finite inputs.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    scores, labels = _prepare_1d(scores, labels)
    if scores.numel() == 0:
        return 0.0
    if not (torch.isfinite(scores).all() and torch.isfinite(labels).all()):
        return float("nan")
    if k == 0:
        return 0.0

    k = min(k, scores.numel())
    order = torch.argsort(scores, descending=True)
    counts, ends, group_pos = _tie_group_stats(
        scores[order], (labels[order] > 0).to(torch.float64)
    )
    if (group_pos[ends <= k] > 0).any():
        return 1.0
    starts = ends - counts
    straddle = (starts < k) & (ends > k)
    if not straddle.any():
        return 0.0
    idx = int(straddle.nonzero(as_tuple=True)[0].item())
    n_pos_group = int(round(group_pos[idx].item()))
    if n_pos_group == 0:
        return 0.0
    group_size = int(counts[idx].item())
    slots = k - int(starts[idx].item())
    if slots > group_size - n_pos_group:
        return 1.0
    if group_size <= 1000:
        return 1.0 - math.comb(group_size - n_pos_group, slots) / math.comb(group_size, slots)
    log_no_hit = (
        math.lgamma(group_size - n_pos_group + 1)
        + math.lgamma(group_size - slots + 1)
        - math.lgamma(group_size - n_pos_group - slots + 1)
        - math.lgamma(group_size + 1)
    )
    return float(1.0 - math.exp(log_no_hit))


# ════════════════════════════════════════════════════════════════════════
# AUROC
# ════════════════════════════════════════════════════════════════════════

def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the ROC curve. Works on a single query of any size.

    Returns 0.5 (random) for degenerate inputs (all positive or all negative),
    and NaN on non-finite inputs.
    Implemented via the rank-based shortcut:
        AUC = (sum_of_positive_ranks - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    """
    scores, labels = _prepare_1d(scores, labels)
    if scores.numel() == 0:
        return 0.5
    if not (torch.isfinite(scores).all() and torch.isfinite(labels).all()):
        return float("nan")

    n_pos = int((labels > 0).sum().item())
    n_neg = labels.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Average 1-indexed ranks for tied scores.
    order = torch.argsort(scores)
    _, counts = torch.unique_consecutive(scores[order], return_counts=True)
    ends = counts.cumsum(0).to(torch.float64)
    starts = ends - counts.to(torch.float64) + 1.0
    sorted_ranks = torch.repeat_interleave(0.5 * (starts + ends), counts)
    pos_rank_sum = sorted_ranks[labels[order] > 0].sum().item()
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


# ════════════════════════════════════════════════════════════════════════
# AUPRC (kept for completeness; not part of the headline lifts)
# ════════════════════════════════════════════════════════════════════════

def auprc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Average precision, equivalent to area under the precision-recall curve.

    Tied scores are evaluated at a single shared threshold (matching standard
    step-function PR curves), making the metric invariant to input order.
    Returns 0.0 for queries with no positives, and NaN on non-finite inputs.
    """
    scores, labels = _prepare_1d(scores, labels)
    if scores.numel() == 0:
        return 0.0
    if not (torch.isfinite(scores).all() and torch.isfinite(labels).all()):
        return float("nan")
    n_pos = int((labels > 0).sum().item())
    if n_pos == 0:
        return 0.0

    order = torch.argsort(scores, descending=True)
    _, ends, group_pos = _tie_group_stats(
        scores[order], (labels[order] > 0).to(torch.float64)
    )
    tp = group_pos.cumsum(0)
    precision = tp / ends.to(torch.float64)
    return float((group_pos * precision).sum().item() / n_pos)


# ════════════════════════════════════════════════════════════════════════
# Aggregation helper
# ════════════════════════════════════════════════════════════════════════

def aggregate(per_query_values: Iterable[float]) -> dict[str, float]:
    """Mean / std / count for a list of per-query metric values."""
    vals = torch.tensor(list(per_query_values), dtype=torch.float64)
    if vals.numel() == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": vals.mean().item(),
        "std":  vals.std().item() if vals.numel() > 1 else 0.0,
        "n":    int(vals.numel()),
    }
