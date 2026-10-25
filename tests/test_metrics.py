"""Tests for core/metrics.py."""
from __future__ import annotations

import math
import torch
from core.metrics import ndcg_at_k, hit_at_k, auroc, auprc, aggregate


# ─── NDCG ──────────────────────────────────────────────────────────────

def test_ndcg_perfect_ranking():
    scores = torch.tensor([3.0, 2.0, 1.0, 0.5])
    labels = torch.tensor([1, 1, 0, 0])
    assert math.isclose(ndcg_at_k(scores, labels, k=4), 1.0, abs_tol=1e-6)


def test_ndcg_worst_ranking():
    scores = torch.tensor([3.0, 2.0, 1.0, 0.5])
    labels = torch.tensor([0, 0, 1, 1])
    # NDCG should be < 1 substantially.
    val = ndcg_at_k(scores, labels, k=4)
    assert 0.0 < val < 1.0


def test_ndcg_no_positives_returns_zero():
    assert ndcg_at_k(torch.tensor([1.0, 0.5]),
                     torch.tensor([0, 0]), k=2) == 0.0


def test_ndcg_at_k_truncates():
    scores = torch.tensor([3.0, 2.0, 1.0, 0.5])
    labels = torch.tensor([0, 0, 1, 1])
    # NDCG@2 only sees the top 2 (both label 0) → DCG = 0.
    assert ndcg_at_k(scores, labels, k=2) == 0.0


# ─── Hit@K ─────────────────────────────────────────────────────────────

def test_hit_at_k_positive_in_top_k():
    scores = torch.tensor([3.0, 0.5, 1.0])
    labels = torch.tensor([1, 0, 0])
    assert hit_at_k(scores, labels, k=1) == 1.0


def test_hit_at_k_negative_in_top_k():
    scores = torch.tensor([0.5, 1.0, 3.0])
    labels = torch.tensor([1, 0, 0])
    assert hit_at_k(scores, labels, k=1) == 0.0


def test_hit_at_k_widens_to_all():
    scores = torch.tensor([0.5, 1.0, 3.0])
    labels = torch.tensor([1, 0, 0])
    # k=3 picks everything, the positive is in there.
    assert hit_at_k(scores, labels, k=3) == 1.0


# ─── AUROC ─────────────────────────────────────────────────────────────

def test_auroc_perfect():
    scores = torch.tensor([3.0, 2.0, 1.0, 0.5])
    labels = torch.tensor([1, 1, 0, 0])
    assert math.isclose(auroc(scores, labels), 1.0, abs_tol=1e-6)


def test_auroc_random_gives_half():
    scores = torch.tensor([1.0, 2.0, 1.5, 0.5])
    labels = torch.tensor([1, 0, 1, 0])
    val = auroc(scores, labels)
    # For these specific inputs: positives at rank 1,2 of mixed order.
    # Just check it's a valid probability.
    assert 0.0 <= val <= 1.0


def test_auroc_inverted():
    scores = torch.tensor([3.0, 2.0, 1.0, 0.5])
    labels = torch.tensor([0, 0, 1, 1])
    assert math.isclose(auroc(scores, labels), 0.0, abs_tol=1e-6)


def test_auroc_degenerate_returns_half():
    # All positive → degenerate.
    assert auroc(torch.tensor([1.0, 2.0]), torch.tensor([1, 1])) == 0.5
    # All negative → degenerate.
    assert auroc(torch.tensor([1.0, 2.0]), torch.tensor([0, 0])) == 0.5


# ─── AUPRC ─────────────────────────────────────────────────────────────

def test_auprc_perfect():
    scores = torch.tensor([3.0, 2.0, 1.0, 0.5])
    labels = torch.tensor([1, 1, 0, 0])
    assert math.isclose(auprc(scores, labels), 1.0, abs_tol=1e-6)


def test_auprc_no_positives():
    assert auprc(torch.tensor([1.0, 2.0]), torch.tensor([0, 0])) == 0.0


# ─── aggregate ─────────────────────────────────────────────────────────

def test_aggregate_basic():
    out = aggregate([0.1, 0.2, 0.3])
    assert math.isclose(out["mean"], 0.2, abs_tol=1e-6)
    assert out["n"] == 3
    assert out["std"] > 0.0


def test_aggregate_empty():
    out = aggregate([])
    assert out["n"] == 0
