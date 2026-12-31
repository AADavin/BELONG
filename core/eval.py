"""Evaluation driver: 5 lifts (prevalence + 4 co-occurrence variants) + AUROC.

Definitions follow the manuscript's Methods.



This driver runs ONLY at end-of-training on the best checkpoint (per
§8.5: ranking metrics require the full candidate pool and are reserved
for end-of-training, not used as the training stopping criterion).

Public API:

    score_model_on_community  --- forward-pass scores for one (community, candidate-pool)
    evaluate                  --- top-level: returns 5 lifts + AUROC over a fold

Per-community evaluation pool (the "balanced pool" of §10.1):
    members of the community + the union of per-member hard non-gut
    negatives drawn from ds.hard_negatives.topk_motu_ids (β semantic:
    indexed by gut mOTU, not by community).

For each held-out community we:
    1. Build labels: 1 for members, 0 for hard negatives.
    2. Score every candidate with the model and with each baseline.
    3. Compute NDCG@K and AUROC per community.
    4. Aggregate across communities.

Lift = mean over communities of (model NDCG / baseline NDCG), per the
§9.2 conceptbox.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

from core.config import Config, load_config
from core.data import membership_threshold_for, CommunityDataset
from core.metrics import ndcg_at_k, auroc, aggregate
from core.baselines import (
    CooccurrenceCommunityAverage,
    CooccurrenceConditional,
    CooccurrencePooled,
    CooccurrencePrevalenceWeighted,
    Prevalence,
    _safe_div,
    all_baselines,
)

LOG = logging.getLogger("core.eval")


# ════════════════════════════════════════════════════════════════════════
# Build evaluation queries from a held-out fold
# ════════════════════════════════════════════════════════════════════════

def _balanced_pool_for_community(
    ds: CommunityDataset,
    community_idx: int,
    *,
    feature_variant: str = "10K",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (candidates, labels, pool_tag) for the balanced eval pool of
    one community.

    Under the β hard-neg semantic each gut mOTU has its own top-K
    non-gut list. The community's evaluation pool is the union of the
    K hard negatives drawn from each member's list, deduplicated. Labels
    are 1 for members, 0 for hard negatives. Candidates are returned as
    *gut-pool* indices for members and *non-gut-pool* indices for hard
    negatives — the caller resolves them to feature-matrix rows.
    """
    motu_idx, _ab = ds.samples["communities"][community_idx]
    members = motu_idx.clone()                                         # gut-pool
    # β + per-variant: collect the K non-gut hard-negs for each member
    # in the given feature variant's space, then dedup.
    topk = ds.hard_negatives["per_variant"][feature_variant]["topk_motu_ids"]   # (n_gut, K)
    hard_negatives = torch.unique(topk[members].reshape(-1))
    candidates = torch.cat([members, hard_negatives])
    pool_tag = torch.cat([
        torch.zeros(members.numel(),        dtype=torch.long),
        torch.ones(hard_negatives.numel(),  dtype=torch.long),
    ])
    labels = torch.cat([
        torch.ones(members.numel(),         dtype=torch.long),
        torch.zeros(hard_negatives.numel(), dtype=torch.long),
    ])
    return candidates, labels, pool_tag



# ════════════════════════════════════════════════════════════════════════
# Score one community with the model
# ════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def score_model_on_community(
    model: nn.Module,
    ds: CommunityDataset,
    community_idx: int,
    candidates: torch.Tensor,
    pool_tag: torch.Tensor,
    *,
    feature_variant: str | None = None,
    config: Config | None = None,
) -> torch.Tensor:
    """Score every candidate against the held-out community context.

    For each (community, candidate) pair we apply equalised masking:
    candidates that are community members get the candidate masked out;
    candidates that are non-gut negatives get a uniformly-random member
    masked. This keeps the K-1 invariant from training and stays
    consistent with the §4.2.2 protocol.

    No rarefaction, no gene dropout — eval mode is deterministic except
    for the random-member mask in the negative branch (handled with a
    fixed RNG so each (community, candidate) is reproducible).
    """
    cfg = config or load_config()
    variant = feature_variant or cfg.features.default_variant
    feat_matrix = ds.features[variant]
    device = next(model.parameters()).device   # tensors are built on CPU then moved here

    motu_idx_full, abundance_full = ds.samples["communities"][community_idx]
    u_frac = float(ds.samples["unassigned_fractions"][community_idx])
    log_offset = cfg.data.abundance_log_offset
    # The DATASET's cutoff, never the config's: on a dataset built at 1% the config
    # value (0.1%) presents every candidate at an abundance no member can have.
    _thr = membership_threshold_for(ds, cfg)
    log_threshold = math.log(_thr + log_offset)
    # Candidate gets the placeholder abundance (training/adapter convention)
    # unless legacy real-abundance mode is explicitly enabled. See score-pool note.
    _real_abund = bool(getattr(cfg.data, "eval_candidate_real_abundance", False))

    # Pre-compute the embedding inputs for the full community ONCE.
    # Each candidate just needs to know which member to mask.
    x_global = torch.tensor([math.log(u_frac + log_offset)],
                            dtype=feat_matrix.dtype).unsqueeze(0)

    rng = torch.Generator().manual_seed(community_idx + 1)             # deterministic

    scores = torch.zeros(candidates.numel(), dtype=torch.float32)

    # Vectorised: build one batch of B candidates, all with K-1 members.
    K_full = motu_idx_full.numel()
    if K_full < 2:
        return scores  # cannot mask one member from a community of size 0/1

    # Each candidate provides its own community-after-masking. We materialise
    # member-feature rows once for the full community and slice per candidate.
    member_rows = torch.tensor(
        [ds.feature_index_of_gut(int(j)) for j in motu_idx_full],
        dtype=torch.long,
    )
    full_member_features = feat_matrix[member_rows]                    # [K, n_clusters]
    log_abund_full = torch.log(abundance_full + log_offset).unsqueeze(1)
    full_x_members = torch.cat([full_member_features, log_abund_full], dim=1)  # [K, in_dim]

    in_dim = full_x_members.shape[1]
    B = candidates.numel()
    K_after = K_full - 1
    x_members_batch = torch.empty(B, K_after, in_dim, dtype=feat_matrix.dtype)
    x_member_mask   = torch.ones(B, K_after, dtype=torch.bool)
    x_candidate_batch = torch.empty(B, in_dim, dtype=feat_matrix.dtype)

    for b, (cand, tag) in enumerate(zip(candidates.tolist(), pool_tag.tolist())):
        if tag == 0:
            # Gut-pool candidate (label=1 if member, else label=0 but tag==0
            # means it WAS in members at construction time → always a member).
            # Mask that member out.
            mask_pos = (motu_idx_full == cand).nonzero(as_tuple=True)[0]
            if mask_pos.numel() == 0:
                # Shouldn't happen given how the balanced pool is built.
                drop_pos = torch.randint(K_full, (1,), generator=rng).item()
            else:
                drop_pos = mask_pos[0].item()
        else:
            # Non-gut hard negative — drop a random member.
            drop_pos = torch.randint(K_full, (1,), generator=rng).item()
        keep = torch.ones(K_full, dtype=torch.bool)
        keep[drop_pos] = False
        x_members_batch[b] = full_x_members[keep]
        # Candidate feature row.
        if tag == 0:
            row = ds.feature_index_of_gut(int(cand))
            cand_abund = (float(abundance_full[mask_pos[0]].item())
                          if (_real_abund and mask_pos.numel())
                          else _thr)
        else:
            row = ds.feature_index_of_non_gut(int(cand))
            cand_abund = _thr
        cand_log = math.log(cand_abund + log_offset)
        x_candidate_batch[b] = torch.cat([
            feat_matrix[row], torch.tensor([cand_log], dtype=feat_matrix.dtype),
        ])

    x_global_batch = x_global.expand(B, 1).clone()
    model.eval()
    out = model(
        x_members_batch.to(device),
        x_candidate_batch.to(device),
        x_global_batch.to(device),
        member_mask=x_member_mask.to(device),
    )
    return out.detach().to(torch.float32).cpu()


def _masked_row_mean(values: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    denom = keep.sum(dim=1)
    return torch.where(
        denom > 0,
        (values * keep.to(values.dtype)).sum(dim=1) / denom.clamp(min=1).to(values.dtype),
        torch.zeros(values.shape[0], dtype=torch.float32),
    )


def _score_baseline_self_excluded(
    bl,
    community_motu_idx: torch.Tensor,
    gut_cands: torch.Tensor,
) -> torch.Tensor:
    """Vectorised self-excluded baseline scoring against ``community_motu_idx``.

    Mirrors ``score_model_on_community``: when scoring a community member,
    exclude that member from the community context so co-occurrence baselines
    cannot inflate member scores via self-co-occurrence (J(m, m) = 1 or
    P(m | m) = 1). Communities with fewer than 2 members return zeros.
    """
    if gut_cands.numel() == 0 or community_motu_idx.numel() < 2:
        return torch.zeros(gut_cands.numel(), dtype=torch.float32)

    if isinstance(bl, Prevalence):
        return bl.score_community(community_motu_idx, gut_cands)

    c = community_motu_idx
    if isinstance(
        bl,
        (CooccurrenceCommunityAverage, CooccurrencePrevalenceWeighted, CooccurrenceConditional),
    ):
        s = bl.support
        if s is None:
            raise RuntimeError(f"{type(bl).__name__}.fit() not called")
        keep = gut_cands.unsqueeze(1) != c.unsqueeze(0)
        inter = s.intersect[gut_cands][:, c]
        if isinstance(bl, CooccurrenceConditional):
            denom = s.prevalence_count[c].unsqueeze(0).expand_as(inter)
            scores = _safe_div(inter, denom)
        else:
            union = (
                s.prevalence_count[gut_cands].unsqueeze(1)
                + s.prevalence_count[c].unsqueeze(0)
                - inter
            )
            scores = _safe_div(inter, union)
            if isinstance(bl, CooccurrencePrevalenceWeighted):
                n_samples = max(bl.n_samples, 1)
                inv_p_m = n_samples / s.prevalence_count[gut_cands].clamp(min=1).to(torch.float32)
                inv_p_i = n_samples / s.prevalence_count[c].clamp(min=1).to(torch.float32)
                scores = scores * (inv_p_m.unsqueeze(1) + inv_p_i.unsqueeze(0))
        return _masked_row_mean(scores, keep)

    if isinstance(bl, CooccurrencePooled):
        s = bl.support
        if s is None:
            raise RuntimeError("CooccurrencePooled.fit() not called")
        c_uniq = torch.unique(c)
        if c_uniq.numel() < 2:
            return torch.zeros(gut_cands.numel(), dtype=torch.float32)
        cnt = s.presence[:, c_uniq].sum(dim=1)                        # [n_samples]
        total_any = (cnt >= 1).sum().to(torch.float32)
        s_m = s.presence[:, gut_cands]                                # [n_samples, |cands|]
        m_count = s_m.sum(dim=0).to(torch.float32)
        in_c = (gut_cands.unsqueeze(1) == c_uniq.unsqueeze(0)).any(dim=1)

        inter = torch.empty(gut_cands.numel(), dtype=torch.float32)
        c_count = torch.full((gut_cands.numel(),), total_any.item(), dtype=torch.float32)
        if in_c.any():
            s_in = s_m[:, in_c]
            inter[in_c] = (s_in & (cnt >= 2).unsqueeze(1)).sum(dim=0).to(torch.float32)
            only_self = (s_in & (cnt == 1).unsqueeze(1)).sum(dim=0).to(torch.float32)
            c_count[in_c] = total_any - only_self
        if (~in_c).any():
            s_out = s_m[:, ~in_c]
            inter[~in_c] = (s_out & (cnt >= 1).unsqueeze(1)).sum(dim=0).to(torch.float32)
        union = m_count + c_count - inter
        return _safe_div(inter, union)

    # Generic fallback for custom baseline implementations.
    out = torch.empty(gut_cands.numel(), dtype=torch.float32)
    for i in range(gut_cands.numel()):
        cand = gut_cands[i:i + 1]
        context = c[c != cand.item()]
        out[i] = bl.score_community(context, cand)[0]
    return out


# ════════════════════════════════════════════════════════════════════════
# Top-level evaluate() — fits baselines once, runs over the val fold
# ════════════════════════════════════════════════════════════════════════

def evaluate(
    model: nn.Module,
    ds: CommunityDataset,
    fold: int,
    *,
    config: Config | None = None,
    ndcg_k: int = 100,
    output_dir: Path | None = None,
    variant_id: str | None = None,
    feature_variant: str | None = None,
) -> dict:
    """End-of-training evaluation: 5 lifts + AUROC + diagnostics on a fold.

    Side effects: fits each baseline on the training fold (same fold split
    as ``train.split_fold``), then scores each held-out community.
    """
    cfg = config or load_config()
    # variant_id labels the architecture (e.g. ECA-1L-d256); feature_variant
    # selects the gene-cluster feature table + hard-negative pool (e.g. 5K).
    # These are DISTINCT keys — conflating them mislooks-up hard_negatives.
    feat_variant = feature_variant or cfg.features.default_variant
    fold_assignment = ds.splits["fold_assignment"]
    train_idxs = (fold_assignment != fold).nonzero(as_tuple=True)[0].tolist()
    val_idxs   = (fold_assignment == fold).nonzero(as_tuple=True)[0].tolist()
    LOG.info("evaluate: fold %d, |train|=%d, |val|=%d", fold,
             len(train_idxs), len(val_idxs))

    # 1. Fit baselines on the training fold.
    train_communities = [ds.samples["communities"][i] for i in train_idxs]
    bls = all_baselines()
    for name, bl in bls.items():
        bl.fit(train_communities, ds.n_gut_motus)
    LOG.info("  %d baselines fitted", len(bls))

    # 2. Per-community ranking evaluation.
    per_comm_model_ndcg     = []
    per_comm_baseline_ndcg  = {name: [] for name in bls}
    per_comm_model_auroc    = []

    for c_idx in val_idxs:
        candidates, labels, pool_tag = _balanced_pool_for_community(ds, c_idx, feature_variant=feat_variant)
        if labels.sum().item() == 0 or labels.numel() < 2:
            continue   # degenerate; skip

        # Model scores
        m_scores = score_model_on_community(
            model, ds, c_idx, candidates, pool_tag,
            feature_variant=feat_variant, config=cfg,
        )
        per_comm_model_ndcg.append(ndcg_at_k(m_scores, labels, k=ndcg_k))
        per_comm_model_auroc.append(auroc(m_scores, labels))

        # Baseline scores — only the gut-pool candidates have meaningful baseline scores;
        # non-gut hard negatives sit outside the (training) community matrix and
        # baselines score them as zero. That's the right behaviour: a non-gut mOTU
        # has no co-occurrence with anything in the gut catalogue, so any score
        # attached to it should be zero.
        gut_mask = (pool_tag == 0)
        gut_cands = candidates[gut_mask]
        gut_labels = labels[gut_mask]                                  # all 1s by construction
        all_labels = labels
        # Build the community as gut-only motu_idx for baselines.
        community_motu_idx = ds.samples["communities"][c_idx][0]

        for name, bl in bls.items():
            # Score every candidate with baseline (self-excluding each member
            # from the community context, matching score_model_on_community).
            # Non-gut candidates get 0.
            scores_all = torch.zeros(candidates.numel(), dtype=torch.float32)
            if gut_cands.numel():
                scores_gut = _score_baseline_self_excluded(bl, community_motu_idx, gut_cands)
                scores_all[gut_mask] = scores_gut
            per_comm_baseline_ndcg[name].append(
                ndcg_at_k(scores_all, all_labels, k=ndcg_k)
            )

    # 3. Compute lifts.
    out = {
        "fold":           fold,
        "n_communities":  len(per_comm_model_ndcg),
        f"model_ndcg@{ndcg_k}":  aggregate(per_comm_model_ndcg),
        "auroc_balanced":        aggregate(per_comm_model_auroc),
    }
    for name in bls:
        baseline_vals = per_comm_baseline_ndcg[name]
        out[f"baseline_{name}_ndcg@{ndcg_k}"] = aggregate(baseline_vals)
        # Per-community lift: model / baseline (skip when baseline is 0).
        lifts = []
        for m, b in zip(per_comm_model_ndcg, baseline_vals):
            if b > 0:
                lifts.append(m / b)
        out[f"lift_over_{name}"] = aggregate(lifts)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        tag = variant_id or "model"
        path = output_dir / f"{tag}_fold{fold}_eval.json"
        with path.open("w") as f:
            json.dump(out, f, indent=2)
        out["eval_path"] = str(path)
    return out
