"""Ranking + classification metrics.

Definitions follow the manuscript's Methods.



All metrics are pure functions over 1-D tensors (per query / per community).
The eval driver loops them across communities and aggregates.
"""
from __future__ import annotations

from typing import Iterable

import torch


# ════════════════════════════════════════════════════════════════════════
# NDCG@K
# ════════════════════════════════════════════════════════════════════════

def ndcg_at_k(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """Normalised discounted cumulative gain at k for binary relevance.

    NDCG = DCG / IDCG, where
        DCG@k  = Σ_{i=1..k} (2^rel_i - 1) / log2(i+1)
        IDCG@k = DCG@k for the perfectly-ranked labels

    Returns 0.0 when there are no positives in the top-k AND no positives
    overall (degenerate query). Returns DCG/IDCG normally otherwise.
    """
    scores = scores.detach().to(torch.float64)
    labels = labels.detach().to(torch.float64)
    if scores.numel() != labels.numel():
        raise ValueError(f"scores ({scores.numel()}) and labels ({labels.numel()}) length mismatch")
    if scores.numel() == 0:
        return 0.0

    k = min(k, scores.numel())
    order = torch.argsort(scores, descending=True)
    top_k_labels = labels[order[:k]]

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
    """1.0 if any of the top-k scoring items is a positive, 0.0 otherwise.

    For per-query Hit@K. To get the population rate, average across queries.
    """
    if scores.numel() == 0:
        return 0.0
    k = min(k, scores.numel())
    order = torch.argsort(scores, descending=True)
    top_k = labels[order[:k]]
    return float((top_k > 0).any().item())


# ════════════════════════════════════════════════════════════════════════
# AUROC
# ════════════════════════════════════════════════════════════════════════

def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the ROC curve. Works on a single query of any size.

    Returns 0.5 (random) for degenerate inputs (all positive or all negative).
    Implemented via the rank-based shortcut:
        AUC = (sum_of_positive_ranks - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    """
    scores = scores.detach().to(torch.float64)
    labels = labels.detach()
    if scores.numel() == 0:
        return 0.5

    n_pos = int((labels > 0).sum().item())
    n_neg = labels.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Average ranks (1-indexed) for ties.
    order = torch.argsort(scores)
    ranks = torch.empty_like(scores, dtype=torch.float64)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=torch.float64)
    # Tied scores get the average rank.
    sorted_scores = scores[order]
    i = 0
    while i < sorted_scores.numel():
        j = i
        while j + 1 < sorted_scores.numel() and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg_rank = (i + j) / 2 + 1
            ranks[order[i:j + 1]] = avg_rank
        i = j + 1

    pos_rank_sum = ranks[(labels > 0)].sum().item()
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


# ════════════════════════════════════════════════════════════════════════
# AUPRC (kept for completeness; not part of the headline lifts)
# ════════════════════════════════════════════════════════════════════════

def auprc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Average precision, equivalent to area under the precision-recall curve.

    Returns 0.0 for queries with no positives.
    """
    scores = scores.detach()
    labels = labels.detach()
    if scores.numel() == 0:
        return 0.0
    order = torch.argsort(scores, descending=True)
    sorted_labels = labels[order].to(torch.float64)

    n_pos = int((labels > 0).sum().item())
    if n_pos == 0:
        return 0.0

    precision_sum = 0.0
    tp = 0
    for i, rel in enumerate(sorted_labels.tolist(), start=1):
        if rel > 0:
            tp += 1
            precision_sum += tp / i
    return precision_sum / n_pos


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
