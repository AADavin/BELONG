"""Masked-LM (GPT-style) training driver — the sole trainer.

Source of truth for hyperparameters: configs/model.yaml

Masks community members and recovers them via an InfoNCE objective over
hard-mined negatives.

Public entry points:

    sample_masked_lm_batch  --- build one training batch with hard-mined negatives.
    collate_masked_lm_triples --- stack triples into a padded batch.
    train_one_epoch_mlm     --- one training epoch.
    validate_mlm            --- val pass: model loss + diagnostics + co-occurrence-baseline
                                scores on the same 101 candidates + lift_hit10 / lift_mrr.
    train_masked_lm         --- full driver per (run label, fold, feature variant).
    score_cooccurrence_on_masked_lm_batch
                            --- per-row co-occurrence scores [B, K_neg+1] on the same
                                candidates the model is scored on.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from core.config import Config, load_config
from core.data import (
    membership_threshold_for,
    CommunityDataset,
    apply_gene_dropout,
    sample_masked_lm_triple,
    sample_u_pool_for_mining,
)
import logging
import time

from core.model import CommunityContext, build_model
from core.masked_lm import masked_lm_loss_with_components, random_floor_loss
from core.baselines import CooccurrenceCommunityAverage
from core.paths import Paths
from core.folds import split_fold, in_dim_from_dataset

LOG = logging.getLogger(__name__)


def _provenance() -> dict:
    """Which code produced a checkpoint — recorded in every saved ``.pt``.

    Answers "were these folds trained by the same build?" months later, when
    the on-disk timestamps no longer prove anything. Best-effort: never let a
    provenance lookup break a training run.
    """
    import platform
    import subprocess

    def _git(*args: str) -> Optional[str]:
        try:
            root = Paths().root
            out = subprocess.run(["git", "-C", str(root), *args],
                                 capture_output=True, text=True, timeout=5)
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None

    return {
        "git_commit": _git("rev-parse", "HEAD"),
        # True if the working tree had uncommitted changes: the commit alone
        # then does not fully describe what ran.
        "git_dirty": bool(_git("status", "--porcelain")),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "host": platform.node(),
    }


# ════════════════════════════════════════════════════════════════════════
# Batch container
# ════════════════════════════════════════════════════════════════════════

@dataclass
class MaskedLMBatch:
    """One masked-LM training batch.

    Tensors live on CPU when returned from ``sample_masked_lm_batch``;
    the training loop is responsible for moving them to the appropriate
    device before the loss step.

    Shapes:
        x_members         [B, K_max, in_dim]      Visible members + log-abundance.
                                                   K_max = max over batch of (K-2).
        x_member_mask     [B, K_max] bool         True = real member, False = padding.
        x_global          [B, 1]                  log(unassigned_fraction + offset).
        x_candidates      [B, K_neg+1, in_dim]    ON THE MODEL'S DEVICE (the index
                                                   tensors beside it stay on the CPU).
                                                   Candidate features, column 0 is the
                                                   target, columns 1..K_neg are the
                                                   hard-mined negatives. All candidates
                                                   share the same placeholder
                                                   log-abundance slot (no abundance
                                                   leak).
        visible_gut_idxs  [B, K_max] long         Gut idxs of the visible community
                                                   members (target + confounder
                                                   removed). Columns past x_member_mask
                                                   are padding (zero). Used by the
                                                   co-occurrence baseline at val time.
        target_gut_idxs   [B] long                gut idx of the masked target.
        confounder_gut_idxs [B] long              gut idx of the masked confounder.
        mined_neg_gut_idxs [B, K_neg] long        gut idxs of the mined negatives.
        sample_idxs       [B] long                community indices (for baselines).
        x_candidates_random [B, K_neg+1, in_dim] or None
                                                  The SAME target against K_neg
                                                  negatives taken from the head of the
                                                  SAME pool, with no model involvement.
                                                  Present only when
                                                  ``with_random_candidates=True``. Both
                                                  candidate sets come from one batch on
                                                  purpose: measuring them on separate
                                                  draws mixes the effect of choosing
                                                  candidates with community-draw noise,
                                                  which is the one thing the comparison
                                                  exists to separate.
    """
    x_members:         torch.Tensor
    x_member_mask:     torch.Tensor
    x_global:          torch.Tensor
    x_candidates:      torch.Tensor
    visible_gut_idxs:  torch.Tensor       # [B, K_max] long, padded; rows align with x_member_mask
    target_gut_idxs:   torch.Tensor
    confounder_gut_idxs: torch.Tensor
    mined_neg_gut_idxs: torch.Tensor
    sample_idxs:       torch.Tensor
    x_candidates_random: Optional[torch.Tensor] = None
    random_neg_gut_idxs: Optional[torch.Tensor] = None


# ════════════════════════════════════════════════════════════════════════
# Triple → padded community batch
# ════════════════════════════════════════════════════════════════════════

def collate_masked_lm_triples(
    triples: list[dict],
) -> dict:
    """Stack a list of masked-LM triples (from ``sample_masked_lm_triple``)
    into padded community-side tensors.

    Returns a dict with keys ``x_members``, ``x_member_mask``, ``x_global``,
    ``target_gut_idxs``, ``confounder_gut_idxs``, ``sample_idxs``.

    Variable-length communities are right-padded with zeros and a per-row
    mask records the valid positions, mirroring ``train.collate_batch``.
    """
    if not triples:
        raise ValueError("cannot collate an empty list of masked-LM triples")

    in_dim = triples[0]["x_members"].shape[1]
    K_max = max(t["x_members"].shape[0] for t in triples)
    B = len(triples)
    dtype = triples[0]["x_members"].dtype

    x_members      = torch.zeros(B, K_max, in_dim, dtype=dtype)
    x_member_mask  = torch.zeros(B, K_max, dtype=torch.bool)
    x_global       = torch.zeros(B, 1, dtype=dtype)
    visible_gut    = torch.zeros(B, K_max, dtype=torch.long)
    target_gut     = torch.zeros(B, dtype=torch.long)
    confounder_gut = torch.zeros(B, dtype=torch.long)
    sample_idxs    = torch.zeros(B, dtype=torch.long)

    for i, t in enumerate(triples):
        K_i = t["x_members"].shape[0]
        x_members[i, :K_i, :] = t["x_members"]
        x_member_mask[i, :K_i] = True
        x_global[i] = t["x_global"]
        visible_gut[i, :K_i] = t["visible_gut_idxs"]
        target_gut[i] = int(t["target_gut_idx"])
        confounder_gut[i] = int(t["confounder_gut_idx"])
        sample_idxs[i] = int(t["sample_idx"])

    return {
        "x_members":           x_members,
        "x_member_mask":       x_member_mask,
        "x_global":            x_global,
        "visible_gut_idxs":    visible_gut,
        "target_gut_idxs":     target_gut,
        "confounder_gut_idxs": confounder_gut,
        "sample_idxs":         sample_idxs,
    }


# ════════════════════════════════════════════════════════════════════════
# Hard mining for masked-LM negatives
# ════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def mine_top_k_negatives(
    model: nn.Module,
    ctx: CommunityContext,
    pool_gut_idxs: torch.Tensor,           # [B, M] long
    feature_matrix_dev: torch.Tensor,      # [n_motus, n_features], on model device
    *,
    k_neg: int,
    chunk_size: int,
    config: Config,
    threshold: float | None = None,
) -> torch.Tensor:
    """Score M candidates per community against the cached ``ctx`` and
    return the top-``k_neg`` indices (gut idxs) per community.

    Mining is done under ``torch.no_grad()`` and (caller's responsibility)
    in eval mode. Inputs must already be on the model's device.

    Args:
        model: the architecture (must expose ``score_candidate``).
        ctx: per-batch cached community encoding (one row per community).
        pool_gut_idxs: [B, M] gut indices of the random candidate pool.
        feature_matrix_dev: gut features mirrored to model device.
        k_neg: number of negatives to keep per community (top-k by score).
        chunk_size: forward chunk over the M candidates to bound memory.
        config: Config (for log_offset and threshold).

    Returns:
        [B, k_neg] long tensor of gut idxs (the mined negatives, ordered
        from highest score to ``k_neg``-th highest).

    The candidate's "log-abundance" slot is set to the threshold-based
    placeholder (no real abundance information leaks — same convention
    as for unlabelled candidates).
    """
    if pool_gut_idxs.dim() != 2:
        raise ValueError(f"pool_gut_idxs must be [B, M], got {tuple(pool_gut_idxs.shape)}")
    B, M = pool_gut_idxs.shape
    if k_neg > M:
        raise ValueError(f"k_neg ({k_neg}) cannot exceed pool size M ({M})")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    # The placeholder abundance every candidate carries. It must be the DATASET's
    # membership cutoff, not the config's: on a dataset built at 1% the config value
    # (0.1%) presents every candidate at an abundance no member can have, a tenfold
    # mismatch that differs per dataset and so is not comparable across the sweep.
    # Target and negatives share it, so it is not a label leak; it is a systematic
    # train/serve mismatch.
    threshold = (config.data.membership_threshold if threshold is None
                 else float(threshold))
    log_offset = config.data.abundance_log_offset
    cand_log = math.log(threshold + log_offset)
    device = feature_matrix_dev.device
    feat_dtype = feature_matrix_dev.dtype

    # Score candidates in chunks to bound peak memory; full M=500 ×
    # 32 communities × 5K features at fp32 is ≈ 320 MB just for the
    # candidate input tensor.
    all_scores = torch.empty(B, M, device=device, dtype=feat_dtype)
    for c0 in range(0, M, chunk_size):
        c1 = min(c0 + chunk_size, M)
        chunk_gut = pool_gut_idxs[:, c0:c1]                              # [B, chunk]
        # Feature lookup: feature_index_of_gut(idx) == idx.
        feats = feature_matrix_dev.index_select(0, chunk_gut.reshape(-1)) \
                                   .reshape(B, c1 - c0, -1)              # [B, chunk, n_feat]
        log_slot = torch.full(
            (B, c1 - c0, 1), cand_log, device=device, dtype=feat_dtype,
        )
        x_cand = torch.cat([feats, log_slot], dim=-1)                    # [B, chunk, in_dim]
        scores = model.score_candidate(ctx, x_cand)                      # [B, chunk]
        all_scores[:, c0:c1] = scores

    # Top-k per row.
    top_idx_in_pool = torch.topk(all_scores, k=k_neg, dim=1).indices     # [B, k_neg]
    mined_gut_idxs = pool_gut_idxs.gather(1, top_idx_in_pool.cpu()
                                          if pool_gut_idxs.device != device
                                          else top_idx_in_pool)
    # Ensure return is on the same device as the caller's input pool.
    return mined_gut_idxs


# ════════════════════════════════════════════════════════════════════════
# Build the candidate features tensor (target + mined negatives)
# ════════════════════════════════════════════════════════════════════════

def build_masked_lm_candidates(
    target_gut_idxs:   torch.Tensor,        # [B] long
    mined_neg_gut_idxs: torch.Tensor,       # [B, K_neg] long
    feature_matrix:    torch.Tensor,        # [n_motus, n_features]
    *,
    training: bool,
    config: Config,
    rng: Optional[torch.Generator] = None,
    threshold: float | None = None,
) -> torch.Tensor:
    """Build the [B, K_neg+1, in_dim] candidate tensor: target + negatives.

    Column 0 of dim 1 is the target; columns 1..K_neg are the mined
    negatives (in the order ``mine_top_k_negatives`` returned them).

    All candidates use the *same* log-abundance placeholder
    (``log(threshold + offset)``) so that the model cannot distinguish
    target from negative via abundance

    Gene dropout is applied per-candidate (same row-independent
    Bernoulli mask) when ``training=True``.
    """
    # The placeholder abundance every candidate carries. It must be the DATASET's
    # membership cutoff, not the config's: on a dataset built at 1% the config value
    # (0.1%) presents every candidate at an abundance no member can have, a tenfold
    # mismatch that differs per dataset and so is not comparable across the sweep.
    # Target and negatives share it, so it is not a label leak; it is a systematic
    # train/serve mismatch.
    threshold = (config.data.membership_threshold if threshold is None
                 else float(threshold))
    log_offset = config.data.abundance_log_offset
    cand_log = math.log(threshold + log_offset)

    B = target_gut_idxs.shape[0]
    K_neg = mined_neg_gut_idxs.shape[1]
    feat_dtype = feature_matrix.dtype

    # Lookup features: target column + negative columns. Concat along
    # candidate axis so column 0 is the target.
    target_rows = target_gut_idxs.to(dtype=torch.long)              # [B]
    neg_rows    = mined_neg_gut_idxs.to(dtype=torch.long)           # [B, K_neg]

    target_feats = feature_matrix.index_select(0, target_rows)      # [B, n_feat]
    neg_feats    = feature_matrix.index_select(0, neg_rows.reshape(-1)) \
                                  .reshape(B, K_neg, -1)            # [B, K_neg, n_feat]

    # Stack: [B, 1+K_neg, n_feat].
    target_feats_3d = target_feats.unsqueeze(1)                     # [B, 1, n_feat]
    cand_feats = torch.cat([target_feats_3d, neg_feats], dim=1)     # [B, 1+K_neg, n_feat]

    # Gene dropout — independent Bernoulli mask per candidate position
    # AND per cluster, matching the pipeline semantics.
    cand_feats = apply_gene_dropout(
        cand_feats, training=training, config=config, rng=rng,
    )

    # Append placeholder log-abundance slot.
    log_slot = torch.full(
        (B, 1 + K_neg, 1), cand_log,
        device=cand_feats.device, dtype=feat_dtype,
    )
    return torch.cat([cand_feats, log_slot], dim=-1)                # [B, 1+K_neg, in_dim]


# ════════════════════════════════════════════════════════════════════════
# End-to-end batch builder
# ════════════════════════════════════════════════════════════════════════

def sample_masked_lm_batch(
    ds: CommunityDataset,
    sample_idxs: list[int],
    *,
    model: nn.Module,
    batch_size: int,
    k_neg: int,
    mining_pool_size: int,
    mining_chunk_size: int,
    feature_variant: Optional[str] = None,
    training: bool,
    config: Optional[Config] = None,
    rng: Optional[torch.Generator] = None,
    with_random_candidates: bool = False,
) -> MaskedLMBatch:
    """Build one masked-LM training batch end-to-end.

    ``with_random_candidates=True`` additionally returns the SAME target scored against
    the head of the SAME pool, unmined. That second set costs one extra candidate tensor
    and no extra sampling, and it is the honest model-versus-baseline comparison — see
    ``validate_mlm``. Both sets share the communities, the targets and the pool, so the
    only thing that differs between them is how the negatives were chosen.

    Steps:
      1. Pick ``batch_size`` random communities from ``sample_idxs``.
      2. For each, build a masked-LM triple (rarefy, mask 2 members).
      3. Stack triples into padded community-side tensors.
      4. Mine ``k_neg`` hard negatives per community using the model's
         CURRENT scores. Mining runs in eval mode under ``no_grad``.
      5. Build the [B, k_neg+1, in_dim] candidate tensor (target + mined,
         all with placeholder log-abundance, with gene-dropout if training).

    The returned batch is on CPU; the loss step in train_mlm.py is
    responsible for moving it to the model's device.

    Args:
        ds: CommunityDataset.
        sample_idxs: pool of community indices to draw from (e.g., the
            train fold). Must contain at least ``batch_size`` entries.
        model: the architecture (used for mining; must expose
            ``encode_community`` and ``score_candidate``).
        batch_size: number of communities per batch.
        k_neg: number of mined negatives per community.
        mining_pool_size: number of random gut-not-here candidates to
            score per community before keeping the top-k_neg.
        mining_chunk_size: forward-chunk over the mining pool to bound
            memory. Typical value 64; reduce to 32 on tight cards.
        feature_variant: e.g., "5K"; defaults to ``cfg.features.default_variant``.
        training: if True, gene-dropout is applied to candidate features
            (per ``cfg.data.gene_dropout_rate``); if False, it is skipped.
        config: Config; defaults to ``load_config()``.
        rng: torch generator for the data-side draws (rarefaction, mask
            selection, mining-pool sampling). The mining forward itself
            does not use this RNG; it is deterministic given the model
            weights and the candidate features.

    Returns:
        MaskedLMBatch on CPU.

    Raises:
        ValueError: degenerate inputs (empty sample_idxs, sizes < 1, etc.).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if k_neg < 1:
        raise ValueError(f"k_neg must be >= 1, got {k_neg}")
    if not sample_idxs:
        raise ValueError("sample_idxs is empty")

    cfg = config or load_config()
    variant = feature_variant or cfg.features.default_variant

    # 1-2. Pick communities and build triples. Communities that fail the
    #      min-richness check (rarefaction collapsed them) are skipped
    #      and resampled, mirroring the resilience pattern in
    #      train.sample_batch.
    triples: list[dict] = []
    # Each triple should succeed in ~1 attempt; allow 5× batch_size before
    # giving up (matches the per-slot retry budget in train.sample_batch).
    max_attempts = 5 * batch_size
    attempt = 0
    py_rng = _detached_python_rng(rng)
    while len(triples) < batch_size:
        if attempt >= max_attempts:
            raise RuntimeError(
                f"sample_masked_lm_batch: gave up after {attempt} attempts to "
                f"build {batch_size} viable triples (got {len(triples)})"
            )
        attempt += 1
        s_idx = py_rng.choice(sample_idxs)
        try:
            t = sample_masked_lm_triple(
                ds, s_idx,
                feature_variant=variant, config=cfg, rng=rng,
            )
            triples.append(t)
        except ValueError:
            # Post-rarefaction richness too low; resample.
            continue

    # 3. Collate into padded batch tensors.
    collated = collate_masked_lm_triples(triples)

    # 4. Move community-side tensors to device, encode under no_grad/eval.
    device = next(model.parameters()).device
    feat_matrix_dev = ds.features_on(device, variant)

    x_members_dev   = collated["x_members"].to(device, non_blocking=True)
    x_member_mask_d = collated["x_member_mask"].to(device, non_blocking=True)
    x_global_dev    = collated["x_global"].to(device, non_blocking=True)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            ctx_eval = model.encode_community(
                x_members_dev, x_global_dev,
                member_mask=x_member_mask_d,
            )

            # 4b. Sample mining pool (B × mining_pool_size random gut-not-here).
            B = len(triples)
            pool_rows = []
            for b in range(B):
                pool_rows.append(
                    sample_u_pool_for_mining(
                        ds, int(collated["sample_idxs"][b].item()),
                        mining_pool_size, config=cfg, rng=rng,
                    )
                )
            pool_gut_idxs = torch.stack(pool_rows, dim=0).to(device, non_blocking=True)

            # 4c. Mine top-k_neg per community.
            mined_neg_gut_idxs = mine_top_k_negatives(
                model, ctx_eval, pool_gut_idxs, feat_matrix_dev,
                k_neg=k_neg, chunk_size=mining_chunk_size, config=cfg,
                threshold=membership_threshold_for(ds, cfg),
            )                                                          # [B, k_neg]
            # The head of the pool. Each slot of the pool is an independent uniform
            # draw over the candidates not in this community, so the head is a uniform
            # draw too — measured over 50,000 draws, head and tail are the same
            # distribution (chi2 z = -0.68) and no community member ever leaks in.
            random_neg_gut_idxs = pool_gut_idxs[:, :k_neg] if with_random_candidates else None
    finally:
        if was_training:
            model.train()

    # 5. Build the candidate tensor on the model's device and LEAVE IT THERE.
    #    It used to be pulled back to the CPU here and pushed straight up again in the
    #    training loop: at campaign settings that is 1.14 GB down and 1.14 GB up per
    #    step, roughly half of all host/device traffic, for nothing. Neither copy is
    #    pinned, so both are synchronous stalls. `.to(device)` downstream is a no-op
    #    when the tensor is already there, so the loop needs no change — and on CPU,
    #    where the tests run, every one of these was already a no-op, which is exactly
    #    why no test could see it.
    target_gut_dev = collated["target_gut_idxs"].to(device, non_blocking=True)
    x_candidates_dev = build_masked_lm_candidates(
        target_gut_dev, mined_neg_gut_idxs, feat_matrix_dev,
        training=training, config=cfg, rng=rng,
        threshold=membership_threshold_for(ds, cfg),
    )                                                                  # [B, k_neg+1, in_dim]

    # The paired unmined set: same target, same pool, no model involvement. Built with
    # `training=False` so gene dropout does not differ between the two sets — the only
    # difference between them must be how the negatives were chosen.
    x_candidates_random_cpu = random_neg_cpu = None
    if random_neg_gut_idxs is not None:
        if training:
            # Gene dropout would then apply to one set and not the other, so the two
            # would not even share a target — a second nuisance difference inside the
            # comparison this pairing exists to make clean.
            raise ValueError(
                "with_random_candidates is for validation: under training=True the two "
                "candidate sets would differ by gene dropout as well as by how the "
                "negatives were chosen.")
        x_candidates_random_cpu = build_masked_lm_candidates(
            target_gut_dev, random_neg_gut_idxs, feat_matrix_dev,
            training=False, config=cfg, rng=rng,
            threshold=membership_threshold_for(ds, cfg),
        ).detach()
        random_neg_cpu = random_neg_gut_idxs.detach().cpu()

    # Index tensors are small and are read on the CPU by the co-occurrence baseline.
    mined_neg_cpu = mined_neg_gut_idxs.detach().cpu()
    x_candidates_cpu = x_candidates_dev.detach()

    return MaskedLMBatch(
        x_members          = collated["x_members"],
        x_member_mask      = collated["x_member_mask"],
        x_global           = collated["x_global"],
        x_candidates       = x_candidates_cpu,
        visible_gut_idxs   = collated["visible_gut_idxs"],
        target_gut_idxs    = collated["target_gut_idxs"],
        confounder_gut_idxs = collated["confounder_gut_idxs"],
        mined_neg_gut_idxs = mined_neg_cpu,
        sample_idxs        = collated["sample_idxs"],
        x_candidates_random = x_candidates_random_cpu,
        random_neg_gut_idxs = random_neg_cpu,
    )


# ════════════════════════════════════════════════════════════════════════
# Internal helpers
# ════════════════════════════════════════════════════════════════════════

def _detached_python_rng(torch_rng: Optional[torch.Generator]):
    """Return a Python ``random.Random`` seeded deterministically from a
    torch generator. We use this for ``random.choice`` over sample_idxs
    so that batch composition is reproducible alongside the torch-side
    ops (rarefaction, mask draws, mining-pool sampling).
    """
    import random
    if torch_rng is None:
        return random.Random()
    # Pull a 32-bit seed from the torch generator without permanently
    # disturbing its state in a surprising way (the generator advances
    # by one int draw, which is fine).
    seed = int(torch.randint(0, 2**31 - 1, (1,), generator=torch_rng).item())
    return random.Random(seed)


# ════════════════════════════════════════════════════════════════════════
# Training step + epoch
# ════════════════════════════════════════════════════════════════════════

def _score_batch_with_grad(
    model: nn.Module,
    batch: MaskedLMBatch,
    device: torch.device,
) -> torch.Tensor:
    """Move the batch to ``device``, encode the community in train+grad
    mode, and score the K_neg+1 candidates against the cached encoding.

    Returns the [B, K_neg+1] score tensor on ``device``. The community
    encoding inside ``sample_masked_lm_batch`` was eval/no_grad (used
    only for mining); this re-encoding feeds the loss path.
    """
    x_m = batch.x_members.to(device, non_blocking=True)
    msk = batch.x_member_mask.to(device, non_blocking=True)
    x_g = batch.x_global.to(device, non_blocking=True)
    x_c = batch.x_candidates.to(device, non_blocking=True)
    ctx = model.encode_community(x_m, x_g, member_mask=msk)
    return model.score_candidate(ctx, x_c)             # [B, K_neg+1]


def train_one_epoch_mlm(
    model: nn.Module,
    ds: CommunityDataset,
    optimizer: torch.optim.Optimizer,
    train_idxs: list[int],
    *,
    k_neg: int,
    mining_pool_size: int,
    mining_chunk_size: int,
    temperature: float = 1.0,
    feature_variant: Optional[str] = None,
    device: Optional[torch.device] = None,
    config: Optional[Config] = None,
    rng: Optional[torch.Generator] = None,
) -> dict[str, float]:
    """Run one masked-LM training epoch.

    Each step:
        1. Sample a batch with hard-mined negatives (encodes once in
           eval/no_grad for mining; that encoding is then discarded).
        2. Re-encode the community in train+grad and score the
           K_neg+1 candidates.
        3. Compute InfoNCE loss + diagnostics, backward, grad-clip,
           optimizer step.

    Returns mean of loss + diagnostic components across all steps.
    """
    cfg = config or load_config()
    device = device or next(model.parameters()).device
    n_batches = cfg.training.train_batches_per_epoch
    if n_batches <= 0:
        n_batches = max(1, len(train_idxs) // cfg.training.batch_size)

    losses: list[float] = []
    comp_sums: dict[str, float] = {}
    model.train()
    for _ in range(n_batches):
        batch = sample_masked_lm_batch(
            ds, train_idxs,
            model=model,
            batch_size=cfg.training.batch_size,
            k_neg=k_neg,
            mining_pool_size=mining_pool_size,
            mining_chunk_size=mining_chunk_size,
            feature_variant=feature_variant,
            training=True,
            config=cfg, rng=rng,
        )
        # sample_masked_lm_batch flips eval/train internally; ensure we
        # are back in train mode for the loss-path forward.
        model.train()
        scores = _score_batch_with_grad(model, batch, device)
        out = masked_lm_loss_with_components(scores, temperature=temperature)
        loss = out["loss"]
        if not torch.isfinite(loss):
            # The model has produced non-finite scores (typically a d=512
            # init blow-up or a downstream NaN propagation). Continuing
            # would burn the rest of the wall-time printing NaN; raise so
            # SLURM marks the job FAILED and we know to investigate.
            raise RuntimeError(
                f"masked-LM loss is non-finite ({loss.item()}); aborting. "
                f"This typically indicates a numerical-stability problem in "
                f"the architecture (e.g. d=512 init NaN). See the run log "
                f"for the last finite epoch."
            )
        optimizer.zero_grad()
        loss.backward()
        if cfg.training.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           cfg.training.grad_clip)
        optimizer.step()
        losses.append(loss.item())
        for k, v in out.items():
            if k == "loss":
                continue
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v.detach())
    n = len(losses)
    return {
        "mean_loss": sum(losses) / n,
        **{f"mean_{k}": v / n for k, v in comp_sums.items()},
    }


# ════════════════════════════════════════════════════════════════════════
# Validation
# ════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def score_cooccurrence_on_masked_lm_batch(
    batch: MaskedLMBatch,
    cooccurrence_baseline: CooccurrenceCommunityAverage,
) -> torch.Tensor:
    """Score the K_neg+1 candidates per community with the co-occurrence baseline,
    against the SAME *visible* community members the model saw.

    For each batch row b:
        candidates_b = [target_gut_idxs[b]] + mined_neg_gut_idxs[b]
        community_b  = visible_gut_idxs[b][x_member_mask[b]]
        scores_b     = CooccurrenceCommunityAverage.score_community(community_b, candidates_b)

    Returns:
        [B, K_neg+1] float tensor on CPU, column 0 is the target's
        co-occurrence score, columns 1..K_neg are the mined negatives'.
        Same column ordering as ``batch.x_candidates``, so the metric
        functions in ``masked_lm.py`` can be reused directly.

    Notes:
        - The baseline must already be ``.fit()``-ted on the train split.
        - Operates entirely on CPU; the CooccurrenceCommunityAverage support tensors are
          cheap and live on CPU regardless of where the model trains.
        - Communities of size 0 (shouldn't happen given min_richness>=3
          and the K-2 mask) yield all-zero scores per the baseline\'s
          documented behaviour.
    """
    B = batch.target_gut_idxs.shape[0]
    K_neg = batch.mined_neg_gut_idxs.shape[1]

    out = torch.empty(B, K_neg + 1, dtype=torch.float32)
    for b in range(B):
        msk_b = batch.x_member_mask[b]                                 # [K_max] bool
        community_b = batch.visible_gut_idxs[b][msk_b]                 # [K_visible] long
        candidates_b = torch.cat([
            batch.target_gut_idxs[b:b+1],                              # [1]
            batch.mined_neg_gut_idxs[b],                               # [K_neg]
        ])                                                             # [K_neg+1] long
        out[b] = cooccurrence_baseline.score_community(community_b, candidates_b)
    return out


def _safe_lift(model_value: float, baseline_value: float) -> float:
    """Compute model/baseline lift; return NaN when the baseline is 0
    (the metric is undefined and any "infinite lift" would mislead).
    """
    if baseline_value == 0.0:
        return float("nan")
    return model_value / baseline_value


@torch.no_grad()
def validate_mlm(
    model: nn.Module,
    ds: CommunityDataset,
    val_idxs: list[int],
    *,
    k_neg: int,
    mining_pool_size: int,
    mining_chunk_size: int,
    temperature: float = 1.0,
    val_batches: int = 0,
    feature_variant: Optional[str] = None,
    device: Optional[torch.device] = None,
    config: Optional[Config] = None,
    rng: Optional[torch.Generator] = None,
    cooccurrence_baseline: Optional[CooccurrenceCommunityAverage] = None,
) -> dict[str, float]:
    """Validate the model on val_idxs by running the masked-LM forward
    path under no_grad / eval. Returns mean model loss + diagnostics +
    (when ``cooccurrence_baseline`` is provided) baseline metrics + lifts.

    TWO REGIMES, because one of them is not a fair comparison.

    MINED: the 100 negatives are the ones the CURRENT MODEL scores highest out of a
    500-organism pool. That is the right signal for training — it is the model's own
    hardest hundred — but scoring the baseline on the same hundred is not a fair
    contest: those candidates were chosen to fool the model, not the baseline. The
    lift is therefore biased AGAINST the model, and increasingly so as it improves.
    (This docstring used to call it "the fair cross-method comparison". It is not.)

    RANDOM: the 100 negatives are the head of the same random pool, with no model
    involvement. Both scorers face the same draw and neither picked it. `lift_random_*`
    is the honest model-versus-baseline number; `lift_*` is a training-health signal.

    Per-epoch re-randomisation: each call draws fresh (target, confounder) pairs.

    val_batches:
        0  → cover val_idxs once, ceiling-divided by batch_size.
        N>0 → run exactly N batches.

    Returns a dict containing:
        mean_loss, mean_target_score, mean_max_neg_score, mean_margin,
        mean_hit_at_1, mean_hit_at_10, mean_mrr   (model)
        mean_baseline_hit_at_1, mean_baseline_hit_at_10,
        mean_baseline_mrr, mean_baseline_margin   (co-occurrence, if provided)
        lift_hit_at_1, lift_hit_at_10, lift_mrr   (model/baseline, MINED — biased
                                                   against the model, see above)
        mean_random_*, mean_random_baseline_*     (the same communities and targets,
        lift_random_hit_at_1, lift_random_hit_at_10,   scored against candidates
        lift_random_mrr                                neither side chose — quote THESE)
    """
    cfg = config or load_config()
    device = device or next(model.parameters()).device

    if val_batches <= 0:
        val_batches = max(1, len(val_idxs) // cfg.training.batch_size)

    losses: list[float] = []
    comp_sums: dict[str, float] = {}
    rnd_sums: dict[str, float] = {}
    rnd_base_sums: dict[str, float] = {}
    base_sums: dict[str, float] = {}
    n_with_baseline = 0
    model.eval()
    for _ in range(val_batches):
        batch = sample_masked_lm_batch(
            ds, val_idxs,
            model=model,
            batch_size=cfg.training.batch_size,
            k_neg=k_neg,
            mining_pool_size=mining_pool_size,
            mining_chunk_size=mining_chunk_size,
            feature_variant=feature_variant,
            training=False,
            config=cfg, rng=rng,
            with_random_candidates=True,
        )
        model.eval()  # sample_masked_lm_batch toggles state internally
        scores = _score_batch_with_grad(model, batch, device)
        out = masked_lm_loss_with_components(scores, temperature=temperature)
        losses.append(out["loss"].item())
        for k, v in out.items():
            if k == "loss":
                continue
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v.detach())

        if cooccurrence_baseline is not None:
            cooc_scores = score_cooccurrence_on_masked_lm_batch(batch, cooccurrence_baseline)
            base_out = masked_lm_loss_with_components(cooc_scores)
            for k, v in base_out.items():
                if k == "loss":
                    continue
                base_sums[k] = base_sums.get(k, 0.0) + float(v.detach())
            n_with_baseline += 1

        # The same communities and the same targets, scored against candidates nobody
        # chose. Drawing a SECOND batch for this — which is what the first version of
        # this did — measures the two regimes on disjoint community samples, so the gap
        # between them mixes the candidate-selection effect with community-draw noise.
        rnd = replace(batch, x_candidates=batch.x_candidates_random,
                      mined_neg_gut_idxs=batch.random_neg_gut_idxs)
        out_r = masked_lm_loss_with_components(
            _score_batch_with_grad(model, rnd, device), temperature=temperature)
        for k, v in out_r.items():
            rnd_sums[k] = rnd_sums.get(k, 0.0) + float(v.detach())
        if cooccurrence_baseline is not None:
            base_r = masked_lm_loss_with_components(
                score_cooccurrence_on_masked_lm_batch(rnd, cooccurrence_baseline))
            for k, v in base_r.items():
                if k != "loss":
                    rnd_base_sums[k] = rnd_base_sums.get(k, 0.0) + float(v.detach())

    n = len(losses)
    result: dict[str, float] = {
        "mean_loss": sum(losses) / n,
        **{f"mean_{k}": v / n for k, v in comp_sums.items()},
        **{f"mean_random_{k}": v / n for k, v in rnd_sums.items()},
    }

    if cooccurrence_baseline is not None and n_with_baseline > 0:
        for k, v in base_sums.items():
            result[f"mean_baseline_{k}"] = v / n_with_baseline
        # Lifts (model / baseline). NaN if baseline is 0.
        result["lift_hit_at_1"]  = _safe_lift(
            result["mean_hit_at_1"],  result["mean_baseline_hit_at_1"])
        result["lift_hit_at_10"] = _safe_lift(
            result["mean_hit_at_10"], result["mean_baseline_hit_at_10"])
        result["lift_mrr"]       = _safe_lift(
            result["mean_mrr"],       result["mean_baseline_mrr"])
        # The honest one: neither scorer chose these candidates.
        for k, v in rnd_base_sums.items():
            result[f"mean_random_baseline_{k}"] = v / n_with_baseline
        for m in ("hit_at_1", "hit_at_10", "mrr"):
            result[f"lift_random_{m}"] = _safe_lift(
                result[f"mean_random_{m}"], result[f"mean_random_baseline_{m}"])
    return result


# ════════════════════════════════════════════════════════════════════════
# Full training driver
# ════════════════════════════════════════════════════════════════════════

def _assert_continuable(state: dict, cfg, variant: str, fold: int, ds) -> None:
    """Refuse a `_last.pt` that does not describe the run we are about to continue.

    A continuation loads weights, an optimizer and a schedule into a model built from
    the CURRENT config. If the architecture, the feature variant, the fold or the
    dataset moved in between, `load_state_dict` either raises somewhere unhelpful or --
    worse -- succeeds, because the shapes happen to match, and the run continues as
    something that was never trained. That is the shape of every defect that has cost
    this project a day: it looks exactly like a working run.

    Checked here, before anything is loaded, naming what differs.
    """
    from dataclasses import asdict

    problems = []
    if state.get("feature_variant") != variant:
        problems.append(f"feature variant {state.get('feature_variant')!r} -> {variant!r}")
    if int(state.get("fold", -1)) != int(fold):
        problems.append(f"fold {state.get('fold')} -> {fold}")
    if int(state.get("n_gut_motus", -1)) != int(ds.n_gut_motus):
        problems.append(f"dataset has {ds.n_gut_motus} gut mOTUs, the state was trained "
                        f"on {state.get('n_gut_motus')}")
    was, now = state.get("model_config") or {}, asdict(cfg.model)
    moved = {k: (was.get(k), now[k]) for k in now
             if k in was and was.get(k) != now[k]}
    if moved:
        problems.append("model config moved: " + ", ".join(
            f"{k} {a!r} -> {b!r}" for k, (a, b) in sorted(moved.items())))
    thr_was = (state.get("data_config") or {}).get("membership_threshold")
    thr_now = asdict(cfg.data).get("membership_threshold")
    if thr_was is not None and thr_was != thr_now:
        problems.append(f"membership threshold {thr_was} -> {thr_now}")
    for key in ("optim_state", "sched_state", "rng_state", "torch_rng_state"):
        if state.get(key) is None:
            problems.append(f"no {key} in the state file: it is a _best.pt, not a "
                            f"_last.pt, and continuing from it would restart the "
                            f"schedule and the data order")
    if problems:
        raise SystemExit("refusing to continue -- the state does not match this run:\n  "
                         + "\n  ".join(problems))


def train_masked_lm(
    variant_id: str,
    ds: CommunityDataset,
    fold: int,
    *,
    resume_from: "Path | str | None" = None,
    resume_lr_scale: float = 1.0,
    continue_from: "Path | str | None" = None,
    k_neg: int,
    mining_pool_size: int,
    mining_chunk_size: int,
    temperature: float = 1.0,
    feature_variant: Optional[str] = None,
    short_log: bool = False,
    val_batches: int = 0,
    config: Optional[Config] = None,
    checkpoint_dir: Optional["object"] = None,    # accept Path or str
    baseline_cache_dir: "Path | str | None" = None,
) -> dict:
    """Full masked-LM training loop for one (variant_id, fold, feature_variant).

    Mirrors the shape of ``core.train.train`` but uses the masked-LM
    loss + sampling. Selection is by best (highest) validation
    ``mean_hit_at_10``; ties broken by lower validation loss.

    Returns a dict with ``best_val_loss``, ``best_val_hit_at_10``,
    ``best_epoch``, ``epochs_run``, and ``checkpoint_path``.
    """
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    cfg = config or load_config()
    # Mining keeps the top k_neg of a mining_pool_size random pool. At k_neg ==
    # mining_pool_size it keeps ALL of them, which is a uniform draw with no mining in
    # it: a run asking for harder negatives would quietly train on easier ones than the
    # baseline. (The low-level miner still allows it — passing k_neg = M is how you ask
    # for the full ordering — but no RUN should be configured that way.)
    if k_neg >= mining_pool_size:
        raise ValueError(
            f"k_neg ({k_neg}) must be smaller than mining_pool_size ({mining_pool_size}), "
            f"or mining selects nothing and the 'hard' negatives are the whole random "
            f"pool. Raise --mining-pool.")
    variant = feature_variant or cfg.features.default_variant
    torch.manual_seed(cfg.training.random_seed)
    rng = torch.Generator().manual_seed(cfg.training.random_seed)

    train_idxs, val_idxs = split_fold(ds, fold)
    in_dim = in_dim_from_dataset(ds, variant)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    LOG.info("training %s (masked-LM) on fold %d feature=%s device=%s "
             "(in_dim=%d, |train|=%d, |val|=%d)",
             variant_id, fold, variant, device,
             in_dim, len(train_idxs), len(val_idxs))
    LOG.info("k_neg=%d  mining_pool=%d  mining_chunk=%d  temperature=%.3f  "
             "random_floor_loss=%.3f",
             k_neg, mining_pool_size, mining_chunk_size, temperature,
             random_floor_loss(k_neg))

    # CooccurrenceCommunityAverage baseline: fit once on the train fold, cache to disk
    # (cached per dataset + fold). In-memory synthetic datasets skip the global disk
    # cache unless an explicit baseline_cache_dir is supplied, so tests do not write
    # into the checkout or reuse stale baselines across mock datasets.
    _cache_dir: Optional[Path] = None
    if baseline_cache_dir is not None:
        _cache_dir = Path(baseline_cache_dir)
    else:
        _src_path = (ds.source or {}).get("path")
        if _src_path and Path(_src_path).is_file():
            _cache_dir = Paths().data_proc / "baselines"

    baseline_cache_path = None
    if _cache_dir is not None:
        _cache_dir.mkdir(parents=True, exist_ok=True)
        # ⛔ The cache key must include the DATASET, not only the fold. Three datasets
        # share a fold numbering, so a fold-only name meant one file served all of them:
        # between two datasets with the same organism count it would be reused silently
        # and corrupt every baseline_hit_at_10 / lift number, which are paper numbers.
        # (Checkpoint selection is by the MODEL's Hit@10, so selection itself was safe.)
        _ds_tag = ((ds.source or {}).get("name") or "unknown").replace(".pt", "")
        _thr = f"{membership_threshold_for(ds, cfg):g}"
        baseline_cache_path = _cache_dir / f"cooccurrence_{_ds_tag}_thr{_thr}_fold{fold}.pt"
    cooccurrence_baseline = None
    if baseline_cache_path is not None and baseline_cache_path.exists():
        LOG.info("loading co-occurrence baseline from cache: %s", baseline_cache_path)
        t0 = time.perf_counter()
        try:
            cooccurrence_baseline = torch.load(baseline_cache_path, weights_only=False)
            LOG.info("baseline loaded in %.1fs", time.perf_counter() - t0)
        except AttributeError as exc:
            # A cache written before the 2026-08-21 rename pickles the class by its old
            # name, so unpickling it fails. Refitting costs a couple of minutes; dying
            # here would cost a queue slot.
            LOG.warning("cache predates the baseline rename (%s); refitting", exc)
    if cooccurrence_baseline is None:
        LOG.info("fitting the co-occurrence baseline on %d train communities", len(train_idxs))
        t0 = time.perf_counter()
        train_communities = [ds.samples["communities"][i] for i in train_idxs]
        cooccurrence_baseline = CooccurrenceCommunityAverage().fit(train_communities, ds.n_gut_motus)
        if baseline_cache_path is not None:
            LOG.info("baseline fitted in %.1fs; saving to %s",
                     time.perf_counter() - t0, baseline_cache_path)
            # ATOMIC. 16 of the 18 campaign runs share one dataset, so submitting them
            # together means 16 jobs miss this cache, fit it, and write the same 2.8 GB
            # path at once. torch.save is not atomic: a job reading a half-written file
            # gets a corrupt pickle and dies hours in, for a reason nothing in its log
            # explains. Write to a private name, then rename: rename IS atomic within a
            # filesystem, so a reader sees either the old file or a complete new one.
            tmp = baseline_cache_path.with_name(
                f".{baseline_cache_path.name}.{os.getpid()}.tmp")
            try:
                torch.save(cooccurrence_baseline, tmp)
                os.replace(tmp, baseline_cache_path)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            LOG.info("baseline fitted in %.1fs (in-memory dataset, skipping disk cache)",
                     time.perf_counter() - t0)

    # The gene vocabulary is only needed by gene_encoder='pathway', which has to know
    # which columns share a pathway. Passing it always keeps one call site.
    model = build_model(in_dim=in_dim, config=cfg,
                        ko_vocab=list(ds.features["cluster_ids"][variant])).to(device)
    # ── resume ────────────────────────────────────────────────────────────
    # Continue from a finished run's BEST checkpoint, usually at a lower learning
    # rate. The first campaign stopped 17 of 18 runs at their first plateau having
    # never dropped the LR, and resuming at the same rate would only find the same
    # plateau — so `resume_lr_scale` is the point of this, not an extra.
    #
    # NOT bit-identical to an uninterrupted run: the RNG and scheduler states are not
    # in the checkpoint, so the data order differs and the schedule restarts. That is
    # a legitimate trajectory, not the same one; the checkpoint records it.
    resumed_from_epoch = -1
    if resume_from is not None:
        prev = torch.load(Path(resume_from), map_location=device, weights_only=False)
        model.load_state_dict(prev["model_state"])
        resumed_from_epoch = int(prev.get("epoch", -1))
        LOG.info("resuming %s from epoch %d of %s", variant_id, resumed_from_epoch,
                 resume_from)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.learning_rate * float(resume_lr_scale),
        weight_decay=cfg.training.weight_decay,
    )
    if resume_from is not None:
        if prev.get("optim_state") is not None:
            optimizer.load_state_dict(prev["optim_state"])
        # Adam's state carries the OLD lr, so the scale has to be reapplied after the
        # load or the resume silently continues at the rate that plateaued.
        for g in optimizer.param_groups:
            g["lr"] = cfg.training.learning_rate * float(resume_lr_scale)
        LOG.info("resumed at lr=%g (%.2gx the configured %g)",
                 optimizer.param_groups[0]["lr"], resume_lr_scale,
                 cfg.training.learning_rate)
    # ── continue: pick a cut run up exactly where the clock stopped it ────
    # DIFFERENT FROM `resume_from`, and deliberately so. `resume_from` rewinds to the
    # BEST checkpoint and starts a new trajectory from those weights at a scaled LR --
    # a legitimate thing to do, but not a continuation: the schedule restarts, the data
    # order restarts, and the epochs after the best are discarded. This restores the
    # LAST state instead -- weights, optimizer, LR schedule, data-order RNG, and the
    # early-stopping counters -- so a run cut by a 24h wall and continued is the same
    # trajectory as one that never stopped. `_assert_continuable` refuses a state whose
    # model or data settings differ, because loading those weights into a different
    # architecture is the failure that looks like a working run.
    _cont = None
    _start_epoch = 0
    _segments = 1
    if continue_from is not None:
        if resume_from is not None:
            raise ValueError("pass continue_from OR resume_from, not both: one carries "
                             "a trajectory forward, the other starts a new one")
        _cont = torch.load(Path(continue_from), map_location=device, weights_only=False)
        _assert_continuable(_cont, cfg, variant, fold, ds)
        model.load_state_dict(_cont["model_state"])
        _start_epoch = int(_cont["epoch"]) + 1
        _segments = int(_cont.get("segments", 1)) + 1
        LOG.info("continuing %s fold %d from epoch %d (segment %d) of %s",
                 variant_id, fold, _start_epoch, _segments, continue_from)

    # ⛔ THE SCHEDULE AND THE STOPPING RULE MUST WATCH THE SAME NUMBER.
    # This used to anneal on mean_random_LOSS while selection and early stopping used
    # mean_random_HIT_AT_10. When the loss drifts down while hit@10 sits flat, the
    # scheduler's patience keeps resetting and the LR never halves, while early
    # stopping counts down and kills the run — so the run dies at its full learning
    # rate having never annealed. belong-gut-p001 fold 0 died exactly that way on
    # 2026-08-22: stopped at lr 1e-3, hit@10 0.9664, while the five other seeds on the
    # SAME fold got two or three halvings and reached 0.9704-0.9738. The folds that
    # trained properly only reached their best after annealing (fold 2: 0.9806 at
    # lr 3.1e-5), so this was worth about 0.7 points on the paper's own model.
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max",
        factor=cfg.training.lr_scheduler_factor,
        patience=cfg.training.lr_scheduler_patience,
        min_lr=1e-6,
    )

    best_val_loss     = float("inf")
    best_val_hit10    = -float("inf")
    best_epoch        = -1
    patience_left     = cfg.training.early_stopping_patience_m
    best_ckpt_path    = None

    if _cont is not None:
        # Every piece of state the loop carries across an epoch boundary. Miss one and
        # the continuation is a new trajectory wearing the old one's name -- which is
        # precisely the thing this exists to stop, and it would not show up as an error.
        optimizer.load_state_dict(_cont["optim_state"])
        scheduler.load_state_dict(_cont["sched_state"])
        # ⛔ `.cpu()` IS NOT OPTIONAL. `torch.load(..., map_location=device)` moves the
        # saved RNG states onto the GPU with everything else, and `set_state` accepts a
        # CPU ByteTensor only. On the laptop (device cpu) the move is a no-op, so the
        # equivalence tests passed while both continuations of abl-mean-bag died on
        # the cluster in under a minute. tests/test_train.py holds this line.
        rng.set_state(_cont["rng_state"].cpu())
        torch.set_rng_state(_cont["torch_rng_state"].cpu())
        if _cont.get("cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in _cont["cuda_rng_state"]])
        best_val_loss  = _cont["best_val_loss"]
        best_val_hit10 = _cont["best_val_hit10"]
        best_epoch     = _cont["best_epoch"]
        patience_left  = _cont["patience_left"]
        LOG.info("  restored: lr=%g patience_left=%d best_epoch=%d best_hit10=%.4f",
                 optimizer.param_groups[0]["lr"], patience_left, best_epoch,
                 best_val_hit10)

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = checkpoint_dir / f"{variant_id}_fold{fold}_best.pt"

    last_ckpt_path = (checkpoint_dir / f"{variant_id}_fold{fold}_last.pt"
                      if checkpoint_dir is not None else None)

    epoch = _start_epoch - 1
    for epoch in range(_start_epoch, cfg.training.max_epochs):
        t_train = time.perf_counter()
        train_metrics = train_one_epoch_mlm(
            model, ds, optimizer, train_idxs,
            k_neg=k_neg,
            mining_pool_size=mining_pool_size,
            mining_chunk_size=mining_chunk_size,
            temperature=temperature,
            feature_variant=variant, device=device,
            config=cfg, rng=rng,
        )
        dt_train = time.perf_counter() - t_train

        do_val = ((epoch + 1) % cfg.training.validation_every_k_epochs == 0
                  or epoch == 0)
        if do_val:
            t_val = time.perf_counter()
            val_rng = torch.Generator().manual_seed(
                (cfg.training.random_seed * 7919 + epoch * 31337) & 0x7FFFFFFF
            )
            val_metrics = validate_mlm(
                model, ds, val_idxs,
                k_neg=k_neg,
                mining_pool_size=mining_pool_size,
                mining_chunk_size=mining_chunk_size,
                temperature=temperature,
                val_batches=val_batches,
                feature_variant=variant, device=device,
                config=cfg, rng=val_rng,
                cooccurrence_baseline=cooccurrence_baseline,
            )
            dt_val = time.perf_counter() - t_val
            # Computed HERE, once, and reused by the selection below, so the scheduler
            # and the stopping rule cannot drift apart again. `mean_random_*` for the
            # same reason as the selection: a loss whose difficulty tracks the model
            # cannot tell a plateau from a harder exam.
            sel_hit10 = val_metrics.get("mean_random_hit_at_10",
                                        val_metrics["mean_hit_at_10"])
            sel_loss = val_metrics.get("mean_random_loss", val_metrics["mean_loss"])
            scheduler.step(sel_hit10)

            lift10 = val_metrics.get("lift_hit_at_10", float("nan"))
            base10 = val_metrics.get("mean_baseline_hit_at_10", float("nan"))
            if short_log:
                LOG.info(
                    # Two lifts on purpose. `lift10` is on the model's own hardest
                    # hundred and is biased against it; `rndlift10` is on candidates
                    # neither scorer chose and is the honest comparison. See
                    # validate_mlm's docstring.
                    "ep %3d  tr=%.4f vl=%.4f hit10=%.3f base10=%.3f lift10=%.3f "
                    "rndhit10=%.3f rndbase10=%.3f rndlift10=%.3f "
                    "mrr=%.3f margin=%.3f t=%.0fs",
                    epoch, train_metrics["mean_loss"], val_metrics["mean_loss"],
                    val_metrics["mean_hit_at_10"], base10, lift10,
                    val_metrics.get("mean_random_hit_at_10", float("nan")),
                    val_metrics.get("mean_random_baseline_hit_at_10", float("nan")),
                    val_metrics.get("lift_random_hit_at_10", float("nan")),
                    val_metrics["mean_mrr"], val_metrics["mean_margin"],
                    dt_train + dt_val,
                )
            else:
                LOG.info(
                    "ep %3d  tr=%.4f vl=%.4f "
                    "hit1=%.3f hit10=%.3f mrr=%.3f margin=%.3f "
                    "base_hit10=%.3f base_mrr=%.3f lift10=%.3f "
                    "tgt=%.3f maxN=%.3f t=%.0fs",
                    epoch, train_metrics["mean_loss"], val_metrics["mean_loss"],
                    val_metrics["mean_hit_at_1"], val_metrics["mean_hit_at_10"],
                    val_metrics["mean_mrr"], val_metrics["mean_margin"],
                    base10, val_metrics.get("mean_baseline_mrr", float("nan")), lift10,
                    val_metrics["mean_target_score"], val_metrics["mean_max_neg_score"],
                    dt_train + dt_val,
                )

            # ⛔ SELECT ON THE METRIC THE MODEL DID NOT CHOOSE THE NEGATIVES FOR.
            # `mean_hit_at_10` is scored against the 100 candidates THIS model rates
            # highest, so as it improves its own exam gets harder and the number moves
            # for reasons unrelated to quality. Measured on one trained checkpoint:
            # Hit@10 0.867 on self-mined negatives against 0.969 on a random draw, and
            # a real fold0-vs-fold1 comparison REVERSES sign between the two (-0.0137
            # self-mined, +0.0137 random) at exactly the magnitude the ablations will
            # be reported at. A smoke run selected epoch 0 — an untrained model —
            # because its own mined negatives were the easiest it would ever face.
            # `mean_random_*` is model-independent by construction and already computed.
            # sel_hit10 / sel_loss come from the scheduler step above — one place.
            improved = sel_hit10 > best_val_hit10 or (
                sel_hit10 == best_val_hit10 and sel_loss < best_val_loss
            )
            if improved:
                best_val_hit10 = sel_hit10
                best_val_loss  = sel_loss
                best_epoch     = epoch
                patience_left  = cfg.training.early_stopping_patience_m
                if best_ckpt_path is not None:
                    _tmp_ckpt = best_ckpt_path.with_name(
                        f".{best_ckpt_path.name}.{os.getpid()}.tmp")
                    torch.save({
                        "variant_id": variant_id,
                        "fold": fold,
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        # asdict(cfg.model) is not the whole architecture: the pathway
                        # groups come from the dataset, so the model supplies them.
                        "model_config": {**asdict(cfg.model), **model.arch_extras()},
                        "feature_variant": variant,
                        "optim_state": optimizer.state_dict(),
                        "val_metrics": val_metrics,
                        "k_neg": k_neg,
                        "mining_pool_size": mining_pool_size,
                        # ── What this model was trained ON, not just how it is shaped. ──
                        # `model_config` alone rebuilds the architecture and says nothing
                        # about the data. Once several datasets differ only by their
                        # presence threshold, two checkpoints can be identical in shape and
                        # incomparable in meaning. Record the data settings and the dataset
                        # identity here so a checkpoint answers that on its own.
                        # The threshold TRAINING USED comes from the dataset, not the
                        # config (membership_threshold_for). Recording the config value
                        # made all 18 checkpoints claim 0.001, including the two runs
                        # whose entire point is a different threshold.
                        "data_config": {**asdict(cfg.data),
                                        "membership_threshold": membership_threshold_for(ds, cfg)},
                        "training_config": asdict(cfg.training),
                        "dataset": dict(getattr(ds, "source", {}) or {}),
                        "random_seed": cfg.training.random_seed,
                        "temperature": temperature,
                        "mining_chunk_size": mining_chunk_size,
                        # Provenance: which code produced these weights. Without
                        # it, "were these folds trained by the same build?" is
                        # unanswerable after the fact.
                        "provenance": _provenance(),
                        "epochs_run": epoch + 1,
                        # What this run continued from, so a resumed result is never
                        # mistaken for a fresh one.
                        "resumed_from": (str(resume_from) if resume_from else None),
                        "resumed_from_epoch": resumed_from_epoch,
                        "resume_lr_scale": float(resume_lr_scale),
                    }, _tmp_ckpt)
                    # ATOMIC. Every job in this campaign ends by SIGKILL at the SLURM
                    # wall, and the launcher treats "the checkpoint exists" as
                    # finished — so a write interrupted mid-save would be indexed as a
                    # completed run and never resubmitted.
                    os.replace(_tmp_ckpt, best_ckpt_path)
            else:
                patience_left -= cfg.training.validation_every_k_epochs  # EPOCHS, not validations:
                # decrementing by one made a patience of 20 mean 100 epochs, which a
                # 16h job never reaches, so early stopping could not fire at all and
                # the SLURM wall was the real stopping rule.
                # A job that hits the SLURM wall dies by SIGKILL with no final write, and
            # the launcher treats an existing checkpoint as a finished run. Without a
            # record of how far it got, "converged at epoch 40" and "killed at epoch 40
            # while still improving" are the same file. Written AFTER the improvement
            # check, or best_epoch always lags a validation behind.
            if checkpoint_dir is not None:
                (checkpoint_dir / "progress.json").write_text(json.dumps({
                    "last_epoch": epoch,
                    "best_epoch": best_epoch,
                    # json.dumps writes a bare -Infinity token for float("inf"), which
                    # Python reads back but JSON.parse rejects and jq silently rewrites
                    # to -1.8e308. None is the honest representation of "not set yet".
                    "best_val_hit10": (best_val_hit10 if best_epoch >= 0 else None),
                    "lr": optimizer.param_groups[0]["lr"],
                    "patience_left": patience_left,
                    "segments": _segments,
                }))

            # ── the LAST state, so a wall-clock kill costs one validation ──
            # Written every validation, beside the best checkpoint and never instead of
            # it: `_best.pt` is the artefact the paper uses, `_last.pt` is the state a
            # continuation needs. They differ whenever the best epoch is not the most
            # recent one, which is most of training. Same atomic write as the best, for
            # the same reason: these jobs die by SIGKILL at the wall, and a half-written
            # state file that loads is worse than one that does not exist.
            if last_ckpt_path is not None:
                _tmp_last = last_ckpt_path.with_name(
                    f".{last_ckpt_path.name}.{os.getpid()}.tmp")
                torch.save({
                    "variant_id": variant_id,
                    "fold": fold,
                    "epoch": epoch,
                    "segments": _segments,
                    "feature_variant": variant,
                    "model_state": model.state_dict(),
                    "model_config": {**asdict(cfg.model), **model.arch_extras()},
                    "data_config": asdict(cfg.data),
                    "optim_state": optimizer.state_dict(),
                    "sched_state": scheduler.state_dict(),
                    # torch.Generator drives the community draw and the mining pool;
                    # the global RNG drives dropout. Both, or the data order after a
                    # continuation is not the order an uninterrupted run would see.
                    "rng_state": rng.get_state(),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": (torch.cuda.get_rng_state_all()
                                       if torch.cuda.is_available() else None),
                    "best_val_loss": best_val_loss,
                    "best_val_hit10": best_val_hit10,
                    "best_epoch": best_epoch,
                    "patience_left": patience_left,
                    "n_gut_motus": ds.n_gut_motus,
                }, _tmp_last)
                os.replace(_tmp_last, last_ckpt_path)
            if patience_left <= 0:
                    LOG.info("  early stopping at epoch %d", epoch)
                    break
        else:
            LOG.info(
                "ep %3d  tr=%.4f t=%.0fs",
                epoch, train_metrics["mean_loss"], dt_train,
            )

    LOG.info("DONE  best_val_loss=%.4f best_val_hit10=%.3f best_epoch=%d epochs_run=%d",
             best_val_loss, best_val_hit10, best_epoch, epoch + 1)
    if best_ckpt_path is not None:
        LOG.info("  checkpoint: %s", best_ckpt_path)

    return {
        "best_val_loss":      best_val_loss,
        "best_val_hit_at_10": best_val_hit10,
        "best_epoch":         best_epoch,
        "epochs_run":         epoch + 1,
        "checkpoint_path":    str(best_ckpt_path) if best_ckpt_path else None,
        # >1 means the run crossed a walltime boundary. Reported so a table can say
        # whether a number came from one sitting or three, without opening the logs.
        "segments":           _segments,
    }

