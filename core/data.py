"""Dataset loader and per-batch operations.

Source of truth for the contract:
    core/DATASET_SPEC.md (offline-build artefact format)
    the manuscript's Methods (per-batch operations)

Per-batch
ops are implemented from scratch following §4 of the manuscript.

All hyperparameters are read from configs/model.yaml via core.config.
NO hardcoded values in this module.

The module exposes:

    CommunityDataset                  --- wraps the .pt; offers eval-time access.
    apply_rarefaction           --- §4.2.1 Rarefaction (per-batch).
    apply_equalised_masking     --- §4.2.2 Equalised masking (per-batch).
    integrate_abundance         --- §4.2.3 Abundance integration (per-batch).
    apply_gene_dropout          --- §4.2.4 Gene dropout on candidate (per-batch).
    sample_negative_candidate   --- pulls one (community, candidate) for N or U.
    sample_training_triple      --- pulls one (community, candidate, label, pool_tag)
                                    from a sample, applying all per-batch ops.

Every per-batch op takes an optional ``config: Config`` parameter.
When None, it loads the default from configs/model.yaml.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch

from core.config import Config, load_config

LOG = logging.getLogger("core.data")

PoolTag = Literal["P", "N", "U"]


def _describe_source(path: Path, ds: "CommunityDataset") -> dict:
    """Identify a dataset file, for the record kept inside every checkpoint.

    Prefers a ``dataset_id`` written by the builder, because hashing a 4 GB file
    on every load would cost more than it is worth. Falls back to size and
    modification time, and says so, rather than reporting a weak fingerprint as
    if it were a checksum.
    """
    meta = ds.meta if isinstance(ds.meta, dict) else {}
    stat = path.stat()
    src = {
        "path": str(path),
        "name": path.name,
        "bytes": stat.st_size,
        "mtime": int(stat.st_mtime),
        "n_samples": ds.n_samples,
        "n_gut_motus": ds.n_gut_motus,
    }
    # "built_at" is what every builder actually writes; this list asked for "built",
    # so the build timestamp was silently dropped from every checkpoint. Nothing
    # crashed — the key simply was not there — which is why it survived.
    for key in ("dataset_id", "membership_threshold", "body_site_filter",
                "built_at", "derivation", "cohort"):
        if key in meta:
            src[key] = meta[key]
    # A content hash, so a checkpoint can name the data it saw even after an rsync.
    # Falling back to size+mtime is weak here: three datasets of near-identical size,
    # and mtime does not survive a transfer. Hash the fields that DEFINE the dataset
    # rather than the file, so it is stable across a re-save.
    if "dataset_id" not in src:
        import hashlib
        h = hashlib.sha256()
        for part in (ds.gut_motus["motu_ids"], ds.samples["sample_ids"]):
            h.update("\n".join(map(str, part)).encode())
        h.update(str(meta.get("membership_threshold", "")).encode())
        src["dataset_id"] = h.hexdigest()[:16]
        src["identified_by"] = "cohort hash (organism ids + sample ids + threshold)"
    else:
        src["identified_by"] = "dataset_id"
    return src


# ════════════════════════════════════════════════════════════════════════
# Dataset wrapper
# ════════════════════════════════════════════════════════════════════════

@dataclass
class CommunityDataset:
    """Lightweight wrapper around the .pt produced by prepare_dataset.py.

    Holds tensors in CPU memory (typical .pt is ~3 GB after the design
    refinement). Move to device in train.py per batch.
    """
    samples:        dict
    gut_motus:      dict
    non_gut_motus:  dict
    features:       dict
    splits:         dict
    hard_negatives: dict
    meta:           dict
    # Where this dataset came from. Filled in by ``load``; empty for a dataset
    # built in memory (the tests do that). Copied into every checkpoint so a
    # trained model records which data it saw, which matters now that several
    # datasets differ only by their presence threshold.
    source:         dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "CommunityDataset":
        path = Path(path)
        LOG.info("loading dataset from %s", path)
        payload = torch.load(path, weights_only=False, map_location="cpu")
        for required in ("samples", "gut_motus", "non_gut_motus",
                         "features", "splits", "hard_negatives", "meta"):
            if required not in payload:
                raise KeyError(f"dataset missing key: {required}")
        ds = cls(**{k: payload[k] for k in (
            "samples", "gut_motus", "non_gut_motus",
            "features", "splits", "hard_negatives", "meta"
        )})
        ds.source = _describe_source(path, ds)
        LOG.info("  %d samples, %d gut mOTUs, %d non-gut mOTUs",
                 ds.n_samples, ds.n_gut_motus, ds.n_non_gut_motus)
        return ds

    @property
    def n_samples(self) -> int:        return len(self.samples["sample_ids"])
    @property
    def n_gut_motus(self) -> int:      return len(self.gut_motus["motu_ids"])
    @property
    def n_non_gut_motus(self) -> int:  return len(self.non_gut_motus["motu_ids"])

    def feature_for(self, motu_id: str, variant: str) -> torch.Tensor:
        idx_map = self.features["motu_index"]
        if motu_id not in idx_map:
            raise KeyError(f"mOTU {motu_id!r} not in feature index")
        return self.features[variant][idx_map[motu_id]]

    def feature_index_of_gut(self, gut_motu_idx: int) -> int:
        # Convention from prepare_dataset.py: gut rows occupy [0, n_gut).
        return gut_motu_idx

    def feature_index_of_non_gut(self, non_gut_motu_idx: int) -> int:
        return self.n_gut_motus + non_gut_motu_idx

    # ── Feature-matrix device cache ──────────────────────────────────────
    # The feature matrix for a given variant is large (~3 GB at fp32 for
    # the 10K variant on the production dataset). We hold it on CPU by
    # default, and lazily mirror it to whichever device the training loop
    # runs on, so that mining and per-community scoring don't pay PCIe
    # transfer per call.
    def features_on(self, device: torch.device, variant: str) -> torch.Tensor:
        """Return the variant's feature matrix on `device`, caching the
        copy so subsequent calls are free.

        The CPU copy in ``self.features[variant]`` is left in place so
        existing callers that read it directly are unaffected.
        """
        cache = getattr(self, "_features_dev_cache", None)
        if cache is None:
            cache = {}
            object.__setattr__(self, "_features_dev_cache", cache)
        key = (variant, str(device))
        if key not in cache:
            mat = self.features[variant]
            cache[key] = mat if mat.device == torch.device(str(device)) else mat.to(device)
        return cache[key]



_THRESHOLD_WARNED: set = set()


def membership_threshold_for(ds: "CommunityDataset", config: Config | None = None) -> float:
    """The membership cutoff a dataset was actually built at.

    Prefers the dataset's own record over the config, because the config is one
    global value and the datasets differ. Falls back to the config for a dataset
    built before builders recorded it, and logs whenever the two disagree so a
    mismatch is visible in the training log rather than only in the results.
    """
    cfg = config or load_config()
    meta = ds.meta if isinstance(ds.meta, dict) else {}
    told = meta.get("membership_threshold")
    if told is None:
        return cfg.data.membership_threshold
    told = float(told)
    if abs(told - cfg.data.membership_threshold) > 1e-12:
        # Once per (dataset, config) pair, not once per triple: this is called from
        # the per-sample path and at production settings it produced ~44k identical
        # warnings per epoch, which buries every other line in the log.
        key = (id(ds), told, cfg.data.membership_threshold)
        if key not in _THRESHOLD_WARNED:
            _THRESHOLD_WARNED.add(key)
            LOG.warning("dataset was built at membership_threshold=%g but config says %g; "
                        "using the dataset's value", told, cfg.data.membership_threshold)
    return told

# ════════════════════════════════════════════════════════════════════════
# Per-batch operations — §4.2 of main.tex
# ════════════════════════════════════════════════════════════════════════

def apply_rarefaction(
    motu_idx: torch.Tensor,
    abundance: torch.Tensor,
    unassigned_fraction: float,
    *,
    config: Config | None = None,
    rng: torch.Generator | None = None,
    threshold: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """§4.2.1 — multinomial rarefaction at fixed depth, preserving U fraction.

    ``threshold`` is the membership cutoff re-applied after resampling. It MUST
    match the cutoff the dataset was built at. Left as None it falls back to
    ``config.data.membership_threshold``, which is correct only for a dataset
    built at that same cutoff.

    ⛔ Why this is a parameter and not just the config. The config hardcodes
    0.1%. A dataset built at 0.01% carries ~155 members per community, and
    re-filtering it at 0.1% here throws away 56% of them, collapsing it back to
    roughly the 0.1% dataset. Nothing would crash and nothing would warn: the
    looser dataset would simply stop being looser. Callers that hold a dataset
    should pass ``membership_threshold_for(ds, cfg)``.
    """
    cfg = config or load_config()
    depth = cfg.data.rarefaction_depth
    threshold = cfg.data.membership_threshold if threshold is None else float(threshold)

    if motu_idx.numel() == 0:
        return motu_idx, abundance

    probs = torch.empty(motu_idx.numel() + 1, dtype=torch.float64)
    probs[:-1] = abundance.to(torch.float64)
    probs[-1]  = unassigned_fraction
    # Clamp negatives to 0. the stored unassigned_fractions can land at
    # tiny negative values (~-1e-7) due to float32 underflow during the
    # build; abundances themselves should be non-negative but we guard
    # both. multinomial() rejects any negative probability outright.
    probs = probs.clamp(min=0.0)
    total = probs.sum()
    if total <= 0:
        # Degenerate sample — fall back to no-op rarefaction. Should be
        # extremely rare; raise so we notice if it ever fires.
        raise RuntimeError(
            f"apply_rarefaction: sample has zero total mass after clamp "
            f"(|motus|={motu_idx.numel()}, U={unassigned_fraction})"
        )
    probs = probs / total

    counts = torch.multinomial(probs, depth, replacement=True, generator=rng)
    bins = torch.bincount(counts, minlength=motu_idx.numel() + 1)
    new_abund_motu = bins[:-1].to(torch.float32) / depth

    keep = new_abund_motu >= threshold
    return motu_idx[keep], new_abund_motu[keep]


def apply_equalised_masking(
    motu_idx: torch.Tensor,
    abundance: torch.Tensor,
    candidate_idx: int,
    label: int,
    *,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """§4.2.2 — equalised masking. No config dependency: pure logic.

    Rare-full-pos edge case: the P pool draws candidates from the
    *pre-rarefaction* community (rare_full_pos, §4.2.1), so the
    candidate may have been removed by rarefaction. In that case the
    candidate is not in ``motu_idx`` and we cannot mask the matching
    member — but the candidate is still genuinely a member of the
    original community, so we just drop a random member (as in the
    label=0 branch). The model is still asked to predict label=1 from
    a community context that does not contain the candidate, which is
    exactly the rare-positive learning scenario.
    """
    if label == 1:
        match = (motu_idx == candidate_idx).nonzero(as_tuple=True)[0]
        if match.numel() > 0:
            keep = torch.ones_like(motu_idx, dtype=torch.bool)
            keep[match[0]] = False
            return motu_idx[keep], abundance[keep], candidate_idx
        # Candidate rarefied out of the community — drop a random member.

    drop = torch.randint(motu_idx.numel(), (1,), generator=rng).item()
    keep = torch.ones_like(motu_idx, dtype=torch.bool)
    keep[drop] = False
    return motu_idx[keep], abundance[keep], candidate_idx


def integrate_abundance(
    member_features: torch.Tensor,
    member_abundance: torch.Tensor,
    unassigned_fraction: float,
    *,
    config: Config | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """§4.2.3 — two-level abundance integration."""
    cfg = config or load_config()
    log_offset = cfg.data.abundance_log_offset

    log_abund = torch.log(member_abundance + log_offset).unsqueeze(1)
    x_members = torch.cat([member_features, log_abund], dim=1)
    x_global  = torch.log(torch.tensor([unassigned_fraction + log_offset]))
    return x_members, x_global


def apply_gene_dropout(
    candidate_features: torch.Tensor,
    *,
    training: bool,
    config: Config | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """§4.2.4 — independent Bernoulli dropout on the candidate's clusters.

    Identity at evaluation time. Applied only to the candidate, never to
    community members.

    Device handling. The mask is generated ON THE CANDIDATE'S DEVICE.

    ⛔ IT USED TO BE BUILT ON THE CPU AND SHIPPED. In the masked-LM path the candidate
    tensor is already on the GPU and is [256, 101, 11064] at campaign settings, so a
    CPU mask meant allocating 1.14 GB of float32 per training step, comparing it, and
    pushing 286 MB of bool over PCIe. Measured, 0.66 s of every step, of which 0.49 s
    was the ``torch.rand`` alone — single-threaded work a GPU cannot help with.

    Determinism is preserved: the device generator is seeded from the CPU ``rng``
    stream, so a run is still reproducible from its seed. The CPU path is unchanged
    and bit-identical, which is what keeps the existing tests meaningful.
    """
    cfg = config or load_config()
    p = cfg.data.gene_dropout_rate

    if not training or p <= 0.0:
        return candidate_features
    dev = candidate_features.device
    if dev.type == "cpu":
        mask = torch.rand(candidate_features.shape, generator=rng) >= p
    else:
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=rng).item())
        gen = torch.Generator(device=dev).manual_seed(seed)
        mask = torch.rand(candidate_features.shape, generator=gen, device=dev) >= p
    return candidate_features * mask


# ════════════════════════════════════════════════════════════════════════
# Negative sampling
# ════════════════════════════════════════════════════════════════════════

def sample_negative_candidate(
    ds: CommunityDataset,
    sample_idx: int,
    pool: PoolTag,
    *,
    anchor_gut_idx: int | None = None,
    feature_variant: str | None = None,
    config: Config | None = None,
    rng: torch.Generator | None = None,
) -> tuple[int, str]:
    """Return (feature_row_index, pool_tag) for a negative candidate.

    Hard-negative semantic (manuscript §8.3): per-mOTU **and** per-variant.
    Each feature variant has its own top-K table indexed by gut mOTU.
    Pool='N' therefore requires ``anchor_gut_idx`` (the gut mOTU whose
    hard-neg list to draw from) and ``feature_variant`` (which variant's
    table to use).

    For pool='U' we use rejection sampling against the sample's
    community. To guard against pathological cases (community covers
    most of the gut pool) we cap the number of tries at
    ``cfg.data.u_pool_sampling_max_tries`` and fall back to a
    deterministic linear scan over the remaining gut mOTUs if the cap is
    hit.
    """
    if pool == "P":
        raise ValueError("sample_negative_candidate doesn't take pool='P'")

    if pool == "N":
        if anchor_gut_idx is None:
            raise ValueError(
                "pool='N' requires anchor_gut_idx (per-mOTU hard-neg semantic)"
            )
        cfg = config or load_config()
        variant = feature_variant or cfg.features.default_variant
        topk = ds.hard_negatives["per_variant"][variant]["topk_motu_ids"]   # (n_gut, K)
        k = topk.shape[1]
        choice = torch.randint(k, (1,), generator=rng).item()
        non_gut_idx = int(topk[anchor_gut_idx, choice].item())
        return ds.feature_index_of_non_gut(non_gut_idx), "N"

    cfg = config or load_config()
    max_tries = cfg.data.u_pool_sampling_max_tries

    _pool = candidate_pool(ds)
    motu_in_community, _ab = ds.samples["communities"][sample_idx]
    in_set = set(motu_in_community.tolist())
    for _ in range(max_tries):
        guess = int(_pool[torch.randint(_pool.numel(), (1,), generator=rng)])
        if guess not in in_set:
            return ds.feature_index_of_gut(guess), "U"
    # Cap reached — fall back to an exhaustive scan. Guaranteed to find
    # an unobserved mOTU as long as community is not the entire gut pool.
    for guess in _pool.tolist():
        if guess not in in_set:
            return ds.feature_index_of_gut(guess), "U"
    raise RuntimeError(
        f"sample {sample_idx}: community covers ALL {ds.n_gut_motus} gut mOTUs; "
        f"no U-pool candidate exists"
    )



def candidate_pool(ds: "CommunityDataset") -> torch.Tensor:
    """The organisms a candidate may be drawn from, as gut indices.

    ⛔ NOT simply ``range(ds.n_gut_motus)``. A cleaned dataset keeps the parent's
    organism rows but only some of them actually appear in a kept community, and
    which ones depends on the membership threshold. Drawing negatives from the full
    row range therefore hands the model organisms that occur in NO community, and
    the proportion changes with the threshold: measured, 7.6% junk at 0.01%, 14.2%
    at 0.1%, 54.7% at 1%.

    That makes hard-negative mining systematically easier the stricter the dataset,
    so loss, Hit@K and MRR are not comparable across the sweep, which is the whole
    reason the sweep exists. Datasets record the survivors as
    ``gut_motus['gut_supported']``; this is the one place that honours it.
    """
    mask = ds.gut_motus.get("gut_supported")
    if mask is None:                       # the parent dataset: every row is in play
        return torch.arange(ds.n_gut_motus)
    cached = getattr(ds, "_candidate_pool_cache", None)
    if cached is None:
        cached = torch.as_tensor(mask).nonzero(as_tuple=True)[0]
        object.__setattr__(ds, "_candidate_pool_cache", cached)
    return cached

def sample_u_pool_for_mining(
    ds: CommunityDataset,
    sample_idx: int,
    pool_size: int,
    *,
    config: Config | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw ``pool_size`` random U-pool candidates for one community.

    Used by the hard-mining path in core.train.sample_batch: per training
    step, each U slot draws ``pool_size`` candidates here, the model scores
    them all in eval mode, and the top-K are used as the actual U training
    candidates. This is the "online mining" leg of hard-negative training.

    Sampled WITHOUT REPLACEMENT from the candidates not currently in the community,
    so every slot is a distinct organism.

    ⛔ IT USED TO REJECTION-SAMPLE ONE SLOT AT A TIME, and that cost two things.

    Speed: one ``torch.randint`` dispatch per slot is 128,000 dispatches per batch of
    256 at pool 500, and 640,000 at pool 2500. Measured, 1.27 ms per community against
    0.077 ms here — 0.32 s of every training step, single-threaded Python a GPU cannot
    help with.

    Correctness: drawing with replacement left duplicates. Measured on the real p001
    pool, 1.2% of slots at pool 500 and 7.1% at pool 2500 — and a duplicated organism
    scores identically in both slots, so both enter the mined top-100 together. That
    made ``sens-pool-2500`` raise negative hardness AND cut the number of distinct
    competitors by ~7%, which moves the metric the other way. The run exists to isolate
    the first effect.

    Returns a 1-D LongTensor of gut-pool indices (length ``pool_size``).
    """
    if pool_size < 1:
        raise ValueError(f"pool_size must be >= 1, got {pool_size}")
    cfg = config or load_config()
    pool = candidate_pool(ds)
    motu_in_community, _ab = ds.samples["communities"][sample_idx]
    keep = torch.ones(ds.n_gut_motus, dtype=torch.bool)
    keep[motu_in_community] = False
    allowed = pool[keep[pool]]
    n = int(allowed.numel())
    if n == 0:
        raise RuntimeError(
            f"sample {sample_idx}: community covers every candidate in the pool "
            f"({ds.n_gut_motus} gut mOTUs)")
    if n < pool_size:
        # Degenerate, and impossible on the real datasets (71 median members against
        # 16,238 candidates). Fall back to drawing WITH replacement so the caller still
        # gets the pool_size it asked for, rather than a short tensor that would trip
        # mine_top_k_negatives' k_neg <= M check somewhere far from here.
        LOG.warning("sample %d: only %d candidates outside the community, "
                    "drawing %d with replacement", sample_idx, n, pool_size)
        return allowed[torch.randint(n, (pool_size,), generator=rng)]
    return allowed[torch.randperm(n, generator=rng)[:pool_size]]


# ════════════════════════════════════════════════════════════════════════
# End-to-end training-triple sampler
# ════════════════════════════════════════════════════════════════════════

def sample_training_triple(
    ds: CommunityDataset,
    sample_idx: int,
    pool: PoolTag,
    *,
    feature_variant: str | None = None,
    training: bool = True,
    config: Config | None = None,
    rng: torch.Generator | None = None,
    u_candidate_override: int | None = None,
) -> dict:
    """Pull one (community, candidate, label, pool_tag) tuple, applying all
    per-batch ops in the order specified by §4.

    Returns a dict ready to feed to a model:
        x_members           [K-1, n_clusters + 1]
        x_global            [1]
        x_candidate         [n_clusters + 1]
        label               int (1 / 0)
        pool                'P' / 'N' / 'U'
    """
    cfg = config or load_config()
    variant = feature_variant or cfg.features.default_variant
    # The DATASET's cutoff, not the config's. This function has no callers outside
    # tests today, but it was the last place a candidate's placeholder abundance still
    # came from the config, and leaving it armed is how a 1% run would be served its
    # candidates at 0.1% the moment anyone revived it.
    threshold   = membership_threshold_for(ds, cfg)
    log_offset  = cfg.data.abundance_log_offset
    min_rich    = cfg.data.min_richness_after_rarefaction

    motu_idx_full, abundance_full = ds.samples["communities"][sample_idx]
    motu_idx_full   = motu_idx_full.clone()
    abundance_full  = abundance_full.clone()
    u_frac = float(ds.samples["unassigned_fractions"][sample_idx])

    # 1. Rarefaction (constructs the model input, but NOT used to pick
    #    positives or N-pool anchors — see rare_full_pos below).
    motu_idx, abundance = apply_rarefaction(
        motu_idx_full.clone(), abundance_full.clone(),
        u_frac, config=cfg, rng=rng,
        threshold=membership_threshold_for(ds, cfg),
    )
    if motu_idx.numel() < min_rich:
        raise ValueError(
            f"sample {sample_idx}: post-rarefaction richness "
            f"{motu_idx.numel()} < {min_rich}"
        )

    # 2. Pick candidate + label.
    # rare_full_pos: positives (and N-pool anchors) are drawn from the FULL
    # pre-rarefaction community, NOT from the rarefied list. This lets
    # the model see rare-but-true positives that rarefaction would have
    # masked out.manuscript §4.2.1.
    if pool == "P":
        pos = torch.randint(motu_idx_full.numel(), (1,), generator=rng).item()
        candidate_gut_idx = int(motu_idx_full[pos].item())
        label = 1
        feature_row = ds.feature_index_of_gut(candidate_gut_idx)
    elif pool == "N":
        # Anchor for hard-neg lookup: pick from FULL community (rare_full_pos).
        anchor_pos = torch.randint(motu_idx_full.numel(), (1,), generator=rng).item()
        anchor_gut_idx = int(motu_idx_full[anchor_pos].item())
        feature_row, _tag = sample_negative_candidate(
            ds, sample_idx, pool,
            anchor_gut_idx=anchor_gut_idx,
            feature_variant=variant,
            config=cfg, rng=rng,
        )
        candidate_gut_idx = -1                          # candidate is non-gut
        label = 0
    else:  # pool == "U"
        if u_candidate_override is not None:
            # Hard-mining path: caller pre-selected this U candidate (gut idx).
            # Skip the rejection-sampling step.
            candidate_gut_idx = int(u_candidate_override)
            feature_row = ds.feature_index_of_gut(candidate_gut_idx)
        else:
            feature_row, _tag = sample_negative_candidate(
                ds, sample_idx, pool, rng=rng,
            )
            # U-pool candidate IS a gut mOTU (just not in this community).
            # feature_index_of_gut(idx) == idx, so:
            candidate_gut_idx = feature_row
        label = 0

    # 3. Equalised masking.
    motu_idx, abundance, _ = apply_equalised_masking(
        motu_idx, abundance, candidate_gut_idx, label=label, rng=rng,
    )

    # 4. Abundance integration (Two-level).
    feat_matrix = ds.features[variant]
    member_rows = torch.tensor(
        [ds.feature_index_of_gut(int(j)) for j in motu_idx],
        dtype=torch.long,
    )
    member_features = feat_matrix[member_rows]
    x_members, x_global = integrate_abundance(
        member_features, abundance, u_frac, config=cfg,
    )

    # 5. Gene dropout on candidate features.
    candidate_features = feat_matrix[feature_row].clone()
    candidate_features = apply_gene_dropout(
        candidate_features, training=training, config=cfg, rng=rng,
    )

    # Candidate "log-abundance" slot.
    if label == 1:
        match_pre = (ds.samples["communities"][sample_idx][0] == candidate_gut_idx)
        cand_abund = float(
            ds.samples["communities"][sample_idx][1][match_pre.nonzero()][0]
        )
    else:
        cand_abund = threshold
    cand_log = math.log(cand_abund + log_offset)
    x_candidate = torch.cat([
        candidate_features,
        torch.tensor([cand_log], dtype=candidate_features.dtype),
    ])

    return {
        "x_members":         x_members,
        "x_global":          x_global,
        "x_candidate":       x_candidate,
        "label":             label,
        "pool":              pool,
        "sample_idx":        sample_idx,
        "candidate_gut_idx": candidate_gut_idx,         # -1 for N pool (non-gut)
    }


# ════════════════════════════════════════════════════════════════════════
# Masked-LM (GPT-style) triple sampler — see the manuscript
# ════════════════════════════════════════════════════════════════════════

def sample_masked_lm_triple(
    ds: CommunityDataset,
    sample_idx: int,
    *,
    feature_variant: str | None = None,
    config: Config | None = None,
    rng: torch.Generator | None = None,
) -> dict:
    """Sample one masked-LM training triple (community side only).

    Pick a community, rarefy it, mask two distinct members at random
    (the *target* and the *confounder*), and return the
    K-2 visible members + abundances + the target/confounder gut idxs.

    The two-mask design prevents an
    identity-from-abundance leak: with one member masked, the residual
    abundance budget would carry information about the masked member's
    abundance and indirectly its identity. With two members masked, the
    residual abundance is split between target and confounder in an
    unknowable way, decoupling the abundance signal from target identity.

    The model later scores the target plus K_neg hard-mined negatives
    against this masked community via InfoNCE; this function is
    responsible only for the community-side state and the target's
    identity.

    Both target and confounder are drawn from the *rarefied* community
    (not the pre-rarefaction one). Rationale: under masked-LM there is
    no rare-full-pos hard-positive use case — the supervision signal is
    the actual presence of the member in the model's input.

    Args:
        ds: dataset.
        sample_idx: index into ``ds.samples["communities"]``.
        feature_variant: feature variant name; defaults to
            ``cfg.features.default_variant``.
        config: Config; defaults to ``load_config()``.
        rng: torch generator for rarefaction + mask draws.

    Returns:
        Dict with keys:
            x_members           [K-2, n_features+1]   visible members + log-abundance.
            x_global            [1]                    log(unassigned_fraction + offset).
            visible_gut_idxs    [K-2] long             gut idxs of the visible members
                                                       (in the same order as x_members rows).
                                                       Used by the co-occurrence baseline at val time.
            target_gut_idx      int                    gut idx of the masked target (the answer).
            confounder_gut_idx  int                    gut idx of the masked confounder.
            sample_idx          int                    for baseline lookup.

    Raises:
        ValueError: if the post-rarefaction richness is below
            ``cfg.data.min_richness_after_rarefaction`` (we cannot
            mask 2 members from a community that small).
    """
    cfg = config or load_config()
    variant = feature_variant or cfg.features.default_variant
    min_rich = cfg.data.min_richness_after_rarefaction

    motu_idx_full, abundance_full = ds.samples["communities"][sample_idx]
    motu_idx_full = motu_idx_full.clone()
    abundance_full = abundance_full.clone()
    u_frac = float(ds.samples["unassigned_fractions"][sample_idx])

    # 1. Rarefaction.
    motu_idx, abundance = apply_rarefaction(
        motu_idx_full, abundance_full,
        u_frac, config=cfg, rng=rng,
        threshold=membership_threshold_for(ds, cfg),
    )
    if motu_idx.numel() < min_rich:
        raise ValueError(
            f"sample {sample_idx}: post-rarefaction richness "
            f"{motu_idx.numel()} < {min_rich}"
        )
    # The two-mask design needs at least 2 members; min_rich >= 2 in
    # configs/model.yaml, but assert defensively.
    # masking knob: hide n_mask members per triple (default 2 = target + 1 confounder).
    # We still PREDICT 1 (the target); the extra masked members are additional confounders that
    # (a) strengthen the abundance-leak decoupling and (b) raise the masking density (BERT-style).
    # The InfoNCE loss + collate are unchanged (1 target + K_neg). See notes/masking_change.md.
    n_mask = int(cfg.data.masked_lm_n_mask)
    K = motu_idx.numel()
    if K < n_mask + 1:
        # Need n_mask masked + >=1 visible member as context. Production min_richness=10 keeps this
        # off for n_mask <= 9; only misconfigured tests / tiny communities trip it.
        raise ValueError(
            f"sample {sample_idx}: masked-LM needs >= {n_mask + 1} members after "
            f"rarefaction (n_mask={n_mask} masked + >=1 visible), got {K}"
        )

    # 2. Pick n_mask distinct members: position 0 = target (predicted), 1.. = confounders (dropped).
    perm = torch.randperm(K, generator=rng)
    masked_pos = perm[:n_mask]
    target_pos     = int(masked_pos[0].item())
    confounder_pos = int(masked_pos[1].item())            # first confounder (back-compat field)
    target_gut_idx     = int(motu_idx[target_pos].item())
    confounder_gut_idx = int(motu_idx[confounder_pos].item())
    masked_gut_idxs    = [int(motu_idx[int(pp)].item()) for pp in masked_pos]

    # 3. Drop ALL masked members from the input.
    keep = torch.ones(K, dtype=torch.bool)
    keep[masked_pos] = False
    motu_idx_visible = motu_idx[keep]
    abundance_visible = abundance[keep]

    # 4. Abundance integration (Two-level, §4.2.3).
    feat_matrix = ds.features[variant]
    member_rows = torch.tensor(
        [ds.feature_index_of_gut(int(j)) for j in motu_idx_visible],
        dtype=torch.long,
    )
    member_features = feat_matrix[member_rows]
    x_members, x_global = integrate_abundance(
        member_features, abundance_visible, u_frac, config=cfg,
    )

    return {
        "x_members":          x_members,
        "x_global":           x_global,
        "visible_gut_idxs":   motu_idx_visible.clone(),
        "target_gut_idx":     target_gut_idx,
        "confounder_gut_idx": confounder_gut_idx,
        "masked_gut_idxs":    masked_gut_idxs,   # all hidden members (target first); for n_mask>2
        "sample_idx":         sample_idx,
    }

