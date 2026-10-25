"""Masked-LM (GPT-style) InfoNCE loss + diagnostics.

Source of truth for the design: the manuscript.

The training regime is: each instance produces a vector of scores
``[B, K_neg+1]`` where column 0 is the score for the masked target and
columns 1..K_neg are scores for hard-mined negative candidates. The
loss asks the model to rank the target above all K_neg negatives.

This module is the *only* place where the masked-LM loss math lives.
``train_mlm.py`` calls ``masked_lm_loss_with_components`` once per
training step and once per validation step, then logs the diagnostic
components alongside the loss.

The functions here are stateless and have no dependency on the
dataset or model; they operate purely on the score tensor. That keeps
them trivial to test and reason about.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


# ════════════════════════════════════════════════════════════════════════
# Loss + components
# ════════════════════════════════════════════════════════════════════════

def masked_lm_loss(scores: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Scalar InfoNCE loss for the masked-LM task.

    ``scores`` has shape ``[B, K_neg+1]`` with column 0 the target's
    score and columns 1..K_neg the K_neg hard-mined negatives' scores.
    The loss is cross-entropy with the target index fixed at 0:

        L  =  −log( exp(s_target) / Σ_k exp(s_k) )

    The reduction is mean across the batch.
    """
    if scores.dim() != 2:
        raise ValueError(f"scores must be [B, K_neg+1], got {tuple(scores.shape)}")
    if scores.shape[1] < 2:
        raise ValueError(
            f"scores must have at least 2 columns (target + >=1 negative), "
            f"got {scores.shape[1]}"
        )
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    targets = torch.zeros(scores.size(0), dtype=torch.long, device=scores.device)
    return F.cross_entropy(scores / temperature, targets)


def masked_lm_loss_with_components(scores: torch.Tensor, temperature: float = 1.0) -> dict:
    """InfoNCE loss + a fixed bag of diagnostic statistics.

    All diagnostics are reductions across the batch dimension; they are
    intended for logging and validation, not for backprop.

    Args:
        scores: [B, K_neg+1] — column 0 is the target.

    Returns:
        Dict with keys:
            loss:           scalar tensor, mean InfoNCE.
            target_score:   mean of scores[:, 0].
            max_neg_score:  mean over batch of max_k scores[:, 1+k].
            margin:         mean of (target_score − max_neg_score) per row;
                            positive ⇒ target dominates its hardest negative.
            hit_at_1:       fraction of rows where no negative strictly
                            outranks the target.
            hit_at_10:      fraction of rows where fewer than 10 negatives
                            strictly outrank the target. If K_neg < 10 the
                            metric saturates (== 1.0); the eval pipeline
                            should pick a K_neg ≥ 10 to make Hit@10
                            meaningful.
            mrr:            mean reciprocal rank, computed as
                            mean( 1 / (1 + #negatives strictly above) ).

    Tie-breaking: ranks are computed via STRICT comparison so that ties
    favour the target (Hit@1 counts a tie as a hit). With float32 scores
    this is rarely material; with float16 it can matter for diagnostic
    cleanliness.
    """
    if scores.dim() != 2:
        raise ValueError(f"scores must be [B, K_neg+1], got {tuple(scores.shape)}")
    if scores.shape[1] < 2:
        raise ValueError(
            f"scores must have at least 2 columns (target + >=1 negative), "
            f"got {scores.shape[1]}"
        )

    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    B, K_plus_1 = scores.shape
    targets = torch.zeros(B, dtype=torch.long, device=scores.device)
    # Temperature scales only the loss (the backprop signal); all
    # diagnostics below are computed on the RAW scores so Hit@K (rank-
    # based, scale-invariant) and margin (raw score units) stay
    # comparable across temperature settings.
    loss = F.cross_entropy(scores / temperature, targets)

    # Defensive NaN/Inf detection: NaN comparisons always return False in
    # torch (`a > b` is False when either is NaN), which silently makes
    # n_above==0 for every row and yields a *phantom-perfect* Hit@1=1
    # / MRR=1. We detect this case and emit NaN diagnostics so the
    # banner shows the truth.
    nan_scores = ~torch.isfinite(scores).all()
    if nan_scores:
        nan = torch.full((), float("nan"), device=scores.device, dtype=torch.float32)
        return {
            "loss":           loss,                   # already NaN; we don't mask it
            "target_score":   nan,
            "max_neg_score":  nan,
            "margin":         nan,
            "hit_at_1":       nan,
            "hit_at_10":      nan,
            "mrr":            nan,
        }

    # Target / negative score reductions.
    target_scores = scores[:, 0]                                        # [B]
    neg_scores    = scores[:, 1:]                                       # [B, K_neg]
    max_neg       = neg_scores.max(dim=1).values                        # [B]

    # Number of negatives STRICTLY outranking the target → 0-indexed rank.
    # rank == 0 ⇔ target is alone at the top (or tied for top, since strict).
    n_above = (neg_scores > target_scores.unsqueeze(1)).sum(dim=1)      # [B] long

    hit_at_1  = (n_above == 0).float().mean()
    hit_at_10 = (n_above < 10).float().mean()
    mrr       = (1.0 / (n_above.float() + 1.0)).mean()

    return {
        "loss":           loss,
        "target_score":   target_scores.detach().mean(),
        "max_neg_score":  max_neg.detach().mean(),
        "margin":         (target_scores - max_neg).detach().mean(),
        "hit_at_1":       hit_at_1.detach(),
        "hit_at_10":      hit_at_10.detach(),
        "mrr":            mrr.detach(),
    }


# ════════════════════════════════════════════════════════════════════════
# Convenience: random-floor reference values for sanity checks
# ════════════════════════════════════════════════════════════════════════

def random_floor_loss(k_neg: int) -> float:
    """The expected InfoNCE loss for a model that scores all candidates
    identically (or random-uniform): −log(1 / (K_neg + 1)) = log(K_neg + 1).

    Used in tests as the "model has learned nothing" reference. Real
    training should drop below this very quickly; if it doesn't, the
    pipeline is broken.
    """
    return math.log(k_neg + 1)
