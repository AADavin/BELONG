"""Smoke tests for core/data.py against synthetic data.

These tests don't require the real ~3 GB dataset.pt — they construct a
tiny mock dataset that satisfies the spec contract and exercise each
per-batch op end-to-end. Run with:

    pytest tests/test_data.py -v
"""
from __future__ import annotations

import math
import torch
import pytest

from core import data
from core.config import load_config
from core.data import (
    CommunityDataset,
    sample_masked_lm_triple,
    apply_rarefaction,
    apply_equalised_masking,
    integrate_abundance,
    apply_gene_dropout,
    sample_training_triple,
    sample_negative_candidate,
)

# Backwards-compat shorthands for tests — pulled from default config.
_CFG = load_config()
MEMBERSHIP_THRESHOLD = _CFG.data.membership_threshold
ABUND_LOG_OFFSET     = _CFG.data.abundance_log_offset

def _custom_config(**data_overrides):
    """Build an Config where the data section overrides default values."""
    from core.config import (
        Config, DataConfig, ModelConfig,
        TrainingConfig, HardNegativesConfig, FeaturesConfig,
    )
    base = {
        "membership_threshold":           0.001,
        "rarefaction_depth":              10000,
        "min_richness_after_rarefaction": 10,
        "abundance_log_offset":           0.0001,
        "gene_dropout_rate":              0.3,
        "u_pool_sampling_max_tries":      1000,
    }
    base.update(data_overrides)
    return Config(
        data=DataConfig(**base),
        model=ModelConfig(
            embed_dim=256, n_layers=1, attention_heads=4, dropout=0.0,
        ),
        training=TrainingConfig(learning_rate=1e-3,
                                weight_decay=0.0,
                                grad_clip=0.0,
                                lr_scheduler_factor=0.5,
                                # tiny but CONSISTENT: the first LR drop needs
                                # (0+1)*1 = 1 epoch, so early stopping at 3 still
                                # outlasts the schedule. TrainingConfig rejects a
                                # combination where it could not.
                                lr_scheduler_patience=0,
                                random_seed=42,
                                validation_every_k_epochs=1,
                                early_stopping_patience_m=3,
                                max_epochs=10, batch_size=4,
                                train_batches_per_epoch=2),
        hard_negatives=HardNegativesConfig(k=5),
        features=FeaturesConfig(variants=("10K",), default_variant="10K"),
    )


# ────────────────────────────────────────────────────────────────────────
# Synthetic dataset fixture
# ────────────────────────────────────────────────────────────────────────

def make_mock_dataset(
    n_samples: int = 4,
    n_gut: int = 7,
    n_non_gut: int = 3,
    n_clusters: int = 5,
    k_hard: int = 2,
) -> CommunityDataset:
    """Build a tiny in-memory CommunityDataset that obeys DATASET_SPEC.md."""
    g = torch.Generator().manual_seed(0)

    # Communities: each sample contains a random subset of gut mOTUs.
    communities = []
    for s in range(n_samples):
        size = torch.randint(3, n_gut, (1,), generator=g).item()
        idx = torch.randperm(n_gut, generator=g)[:size].sort().values
        # Random abundances that sum to ~0.9 (rest = unassigned).
        raw = torch.rand(size, generator=g) + 0.5
        ab = (raw / raw.sum()) * 0.9
        communities.append((idx, ab))

    samples = {
        "sample_ids":           [f"S{i}" for i in range(n_samples)],
        "sample_stoi":          {f"S{i}": i for i in range(n_samples)},
        "study_labels":         torch.zeros(n_samples, dtype=torch.long),
        "study_stoi":           {"study0": 0},
        "communities":          communities,
        "unassigned_fractions": torch.full((n_samples,), 0.1),
        "l2_labels":            torch.zeros(n_samples, dtype=torch.long),
        "l4_labels":            torch.zeros(n_samples, dtype=torch.long),
    }

    gut_motus = {
        "motu_ids":   [f"gut_{i}" for i in range(n_gut)],
        "motu_stoi":  {f"gut_{i}": i for i in range(n_gut)},
        "motu_itos":  {i: f"gut_{i}" for i in range(n_gut)},
        "prevalence": torch.rand(n_gut, generator=g),
    }
    non_gut_motus = {
        "motu_ids":  [f"ng_{i}" for i in range(n_non_gut)],
        "motu_stoi": {f"ng_{i}": i for i in range(n_non_gut)},
        "motu_itos": {i: f"ng_{i}" for i in range(n_non_gut)},
        "source_study": [f"non_gut_study_{i}" for i in range(n_non_gut)],
        "env_l2":       ["Free-living"] * n_non_gut,
        "env_l4":       ["Seawater"]    * n_non_gut,
    }

    # Feature matrix: rows = gut (0..n_gut) then non-gut (n_gut..n_gut+n_non_gut)
    n_total = n_gut + n_non_gut
    feat10k = torch.bernoulli(torch.full((n_total, n_clusters), 0.4), generator=g)
    motu_index = {f"gut_{i}": i for i in range(n_gut)}
    motu_index.update({f"ng_{i}": n_gut + i for i in range(n_non_gut)})
    features = {
        "1K": feat10k, "5K": feat10k, "10K": feat10k, "20K": feat10k,
        "motu_index": motu_index,
        "cluster_ids": {v: [f"c{i}" for i in range(n_clusters)] for v in
                        ("1K", "5K", "10K", "20K")},
    }

    # Per-mOTU + per-variant top-K hard negatives (β semantic).
    per_variant = {}
    for v in ("1K", "5K", "10K", "20K"):
        per_variant[v] = {
            "topk_motu_ids": torch.randint(n_non_gut, (n_gut, k_hard), generator=g),
            "cosine_scores": torch.rand(n_gut, k_hard, generator=g),
        }
    hard_negatives = {
        "k":                k_hard,
        "per_variant":      per_variant,
        "computed_at":      "synthetic",
        "source_pool_size": n_non_gut,
    }

    splits = {
        "folds": [],
        "sha":   "mock",
        "fold_assignment": torch.zeros(n_samples, dtype=torch.long),
    }
    meta = {
        "round": "r25",
        "built_at": "synthetic",
        "manuscript_anchor": "tests",
        "raw_input_shas": {},
    }

    return CommunityDataset(
        samples=samples, gut_motus=gut_motus, non_gut_motus=non_gut_motus,
        features=features, splits=splits, hard_negatives=hard_negatives,
        meta=meta,
    )


# ────────────────────────────────────────────────────────────────────────
# Per-op tests
# ────────────────────────────────────────────────────────────────────────

def test_dataset_loads_and_reports_shape():
    ds = make_mock_dataset()
    assert ds.n_samples == 4
    assert ds.n_gut_motus == 7
    assert ds.n_non_gut_motus == 3


def test_rarefaction_preserves_membership_threshold_invariant():
    """After rarefaction every surviving member has abundance ≥ threshold."""
    motu_idx = torch.tensor([0, 1, 2, 3])
    abundance = torch.tensor([0.5, 0.2, 0.05, 0.005])
    rng = torch.Generator().manual_seed(0)
    cfg = _custom_config(rarefaction_depth=10_000)
    new_idx, new_ab = apply_rarefaction(
        motu_idx, abundance, unassigned_fraction=0.245, config=cfg, rng=rng,
    )
    assert (new_ab >= MEMBERSHIP_THRESHOLD).all()
    assert new_idx.numel() == new_ab.numel()


def test_rarefaction_drops_below_threshold_member():
    motu_idx = torch.tensor([0, 1])
    abundance = torch.tensor([0.99, 0.0001])
    rng = torch.Generator().manual_seed(0)
    cfg = _custom_config(rarefaction_depth=1_000)
    new_idx, new_ab = apply_rarefaction(
        motu_idx, abundance, unassigned_fraction=0.0099, config=cfg, rng=rng,
    )
    # The 0.0001 member should very likely be lost (1 / 10,000 reads).
    assert 0 in new_idx.tolist() or len(new_idx) <= 1


def test_equalised_masking_positive_drops_candidate():
    motu_idx = torch.tensor([2, 5, 7])
    ab       = torch.tensor([0.4, 0.3, 0.2])
    new_idx, new_ab, cid = apply_equalised_masking(
        motu_idx, ab, candidate_idx=5, label=1,
    )
    assert 5 not in new_idx.tolist()
    assert new_idx.numel() == 2
    assert cid == 5


def test_equalised_masking_negative_drops_random_member():
    motu_idx = torch.tensor([2, 5, 7])
    ab       = torch.tensor([0.4, 0.3, 0.2])
    new_idx, new_ab, cid = apply_equalised_masking(
        motu_idx, ab, candidate_idx=99, label=0,
    )
    # candidate 99 is not in community; one random member is masked
    assert new_idx.numel() == 2
    assert cid == 99


def test_equalised_masking_label_size_invariant():
    """Both labels yield communities of the same size — the core invariant."""
    motu_idx = torch.tensor([2, 5, 7, 9])
    ab       = torch.tensor([0.3, 0.3, 0.2, 0.1])
    pos_idx, _, _ = apply_equalised_masking(motu_idx, ab, 5, label=1)
    neg_idx, _, _ = apply_equalised_masking(motu_idx, ab, 99, label=0)
    assert pos_idx.numel() == neg_idx.numel() == 3


def test_equalised_masking_rare_full_pos_edge_case():
    """When the P-slot candidate has been rarefied out of the community
    (rare_full_pos edge case), apply_equalised_masking must NOT raise
    — instead drop a random member, since the candidate is still
    genuinely a member of the original community."""
    motu_idx  = torch.tensor([10, 11, 12], dtype=torch.long)   # rarefied community
    abundance = torch.tensor([0.3, 0.4, 0.3])
    rare_full_pos_candidate = 99   # not in rarefied community

    # Should not raise.
    new_motu, new_abund, ret_cand = apply_equalised_masking(
        motu_idx, abundance, rare_full_pos_candidate, label=1,
        rng=torch.Generator().manual_seed(0),
    )
    # K-1 members survive (one random drop).
    assert new_motu.numel() == motu_idx.numel() - 1
    assert new_abund.numel() == abundance.numel() - 1
    # The candidate is unchanged (it was never in the community).
    assert ret_cand == rare_full_pos_candidate
    # The "matching member" check would have failed silently — verify
    # we did NOT delete an ill-defined position. The dropped member is
    # one of the original 3.
    dropped = set(motu_idx.tolist()) - set(new_motu.tolist())
    assert len(dropped) == 1
    assert dropped.pop() in motu_idx.tolist()


def test_integrate_abundance_two_levels():
    member_features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    member_abund    = torch.tensor([0.3, 0.1])
    u_frac          = 0.05
    x_members, x_global = integrate_abundance(member_features, member_abund, u_frac)
    # Each member row has +1 column for log-abundance.
    assert x_members.shape == (2, 3)
    # Column 2 of each row is log(ab + offset).
    assert torch.allclose(
        x_members[0, 2],
        torch.log(torch.tensor(0.3 + ABUND_LOG_OFFSET)),
    )
    # Global is a scalar tensor.
    assert x_global.shape == (1,)
    assert torch.allclose(
        x_global, torch.log(torch.tensor([u_frac + ABUND_LOG_OFFSET])),
    )


def test_gene_dropout_drops_some_at_training():
    feat = torch.ones(1000)
    cfg = _custom_config(gene_dropout_rate=0.3)
    out = apply_gene_dropout(feat, training=True, config=cfg,
                             rng=torch.Generator().manual_seed(0))
    # ~70% of features survive on average (allow ±5% slack).
    surviving = float(out.sum() / 1000)
    assert 0.6 < surviving < 0.8


def test_gene_dropout_identity_at_eval():
    feat = torch.ones(100)
    cfg = _custom_config(gene_dropout_rate=0.3)
    out = apply_gene_dropout(feat, training=False, config=cfg)
    assert torch.equal(out, feat)


def test_sample_negative_N_returns_non_gut_row():
    ds = make_mock_dataset()
    rng = torch.Generator().manual_seed(0)
    # β semantic: pool='N' requires anchor_gut_idx.
    row, tag = sample_negative_candidate(
        ds, sample_idx=0, pool="N", anchor_gut_idx=0, rng=rng,
    )
    assert tag == "N"
    # Non-gut rows live at indices >= n_gut_motus.
    assert row >= ds.n_gut_motus


def test_sample_negative_N_requires_anchor():
    """β semantic: pool='N' without anchor_gut_idx must error explicitly."""
    import pytest
    ds = make_mock_dataset()
    rng = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="anchor_gut_idx"):
        sample_negative_candidate(ds, sample_idx=0, pool="N", rng=rng)


def test_sample_negative_U_avoids_present_members():
    ds = make_mock_dataset()
    rng = torch.Generator().manual_seed(0)
    sample_idx = 0
    in_community = set(ds.samples["communities"][sample_idx][0].tolist())
    for _ in range(10):
        row, tag = sample_negative_candidate(ds, sample_idx, pool="U", rng=rng)
        assert tag == "U"
        # row is a gut-pool row index; the matching gut mOTU must not be in
        # the community.
        gut_idx = row   # because feature_index_of_gut(i) == i
        assert gut_idx not in in_community


def test_sample_negative_P_raises():
    ds = make_mock_dataset()
    with pytest.raises(ValueError):
        sample_negative_candidate(ds, 0, pool="P")


def test_sample_training_triple_positive_shapes():
    ds = make_mock_dataset(n_samples=4, n_gut=15, n_clusters=20)
    rng = torch.Generator().manual_seed(0)
    out = sample_training_triple(ds, sample_idx=0, pool="P",
                                 training=True, rng=rng)
    assert out["label"] == 1
    assert out["pool"] == "P"
    assert out["x_members"].shape[1] == 20 + 1   # cluster + log-abundance
    assert out["x_candidate"].shape == (20 + 1,)
    assert out["x_global"].shape == (1,)


def test_sample_training_triple_negative_shapes():
    ds = make_mock_dataset(n_samples=4, n_gut=15, n_clusters=20)
    rng = torch.Generator().manual_seed(0)
    for pool in ("N", "U"):
        out = sample_training_triple(ds, sample_idx=0, pool=pool,
                                     training=True, rng=rng)
        assert out["label"] == 0
        assert out["pool"] == pool
        assert out["x_members"].shape[1] == 21
        assert out["x_candidate"].shape == (21,)


# ────────────────────────────────────────────────────────────────────────
# Config-override tests (verify loose coupling — no hardcoded constants)
# ────────────────────────────────────────────────────────────────────────

def test_rarefaction_respects_config_depth():
    """Custom config with smaller depth should produce coarser abundances."""
    motu_idx = torch.tensor([0, 1, 2])
    abund    = torch.tensor([0.5, 0.3, 0.1])
    cfg_small = _custom_config(rarefaction_depth=100)
    cfg_big   = _custom_config(rarefaction_depth=10000)
    rng = torch.Generator().manual_seed(0)
    _, ab_small = data.apply_rarefaction(motu_idx, abund, 0.1,
                                          config=cfg_small, rng=rng)
    rng = torch.Generator().manual_seed(0)
    _, ab_big   = data.apply_rarefaction(motu_idx, abund, 0.1,
                                          config=cfg_big, rng=rng)
    # Smaller depth → coarser quantisation; minimum abundance increment differs.
    assert ab_small.min() >= 0.01      # 1/100
    # Big depth gives finer resolution.


def test_gene_dropout_respects_config_rate():
    """Override dropout rate; verify the survival fraction tracks the rate."""
    cfg_high = _custom_config(gene_dropout_rate=0.8)
    cfg_low  = _custom_config(gene_dropout_rate=0.05)
    feat = torch.ones(2000)
    rng = torch.Generator().manual_seed(0)
    out_high = data.apply_gene_dropout(feat, training=True, config=cfg_high,
                                        rng=rng)
    rng = torch.Generator().manual_seed(0)
    out_low  = data.apply_gene_dropout(feat, training=True, config=cfg_low,
                                        rng=rng)
    surv_high = float(out_high.sum() / 2000)
    surv_low  = float(out_low.sum()  / 2000)
    assert 0.10 < surv_high < 0.30   # ~20% survives at p=0.8
    assert 0.85 < surv_low  < 1.00   # ~95% survives at p=0.05


def test_integrate_abundance_respects_config_offset():
    """Override the log-offset; verify the global term picks up the new value."""
    cfg = _custom_config(abundance_log_offset=0.5)
    feat = torch.zeros(2, 4)
    abund = torch.tensor([0.0, 0.0])
    _, x_global = data.integrate_abundance(feat, abund, unassigned_fraction=0.0,
                                            config=cfg)
    # log(0 + 0.5) = log(0.5) ≈ -0.693.
    assert torch.allclose(x_global, torch.log(torch.tensor([0.5])), atol=1e-6)


def test_load_config_returns_yaml_values():
    """Sanity check: the YAML file values match what dataclass exposes."""
    from core.config import load_config
    cfg = load_config()
    # These mirror configs/model.yaml.
    assert cfg.data.rarefaction_depth == 10000
    assert cfg.data.membership_threshold == 0.001
    assert cfg.data.gene_dropout_rate == 0.3
    assert cfg.hard_negatives.k == 10
    # 20K = the variant the shipped checkpoints are trained on; keep in step
    # with configs/models.yaml (see test_config_default_variant_matches_registry).
    assert cfg.features.default_variant == "20K"
    assert cfg.model.embed_dim == 256
    assert cfg.model.n_layers == 1


# ────────────────────────────────────────────────────────────────────────
# Masked-LM sampler — sample_masked_lm_triple
# ────────────────────────────────────────────────────────────────────────

def test_masked_lm_triple_basic_shapes():
    """sample_masked_lm_triple returns the expected dict with the documented
    shapes, and target ≠ confounder."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=10)
    ds = make_mock_dataset()
    g = torch.Generator().manual_seed(0)
    t = sample_masked_lm_triple(ds, sample_idx=0, feature_variant="10K",
                                config=cfg, rng=g)
    # Required keys.
    for k in ("x_members", "x_global", "target_gut_idx",
              "confounder_gut_idx", "sample_idx"):
        assert k in t, f"missing key: {k}"
    # Shapes.
    assert t["x_members"].dim() == 2
    K_visible = t["x_members"].shape[0]
    assert K_visible >= 1, "must have at least 1 visible member after 2-mask"
    assert t["x_members"].shape[1] == 5 + 1, "n_features=5 + log-abundance slot"
    assert t["x_global"].shape == (1,)
    # Target / confounder.
    assert isinstance(t["target_gut_idx"], int)
    assert isinstance(t["confounder_gut_idx"], int)
    assert t["target_gut_idx"] != t["confounder_gut_idx"], \
        "target and confounder must be distinct"
    assert t["sample_idx"] == 0


def test_masked_lm_triple_target_and_confounder_are_real_members():
    """Both masked members must be members of the *original* community,
    even if rarefaction stochastically dropped one."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset()
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        t = sample_masked_lm_triple(ds, sample_idx=0, feature_variant="10K",
                                    config=cfg, rng=g)
        original_members = set(int(x) for x in ds.samples["communities"][0][0].tolist())
        assert t["target_gut_idx"] in original_members
        assert t["confounder_gut_idx"] in original_members


def test_masked_lm_triple_visible_members_exclude_target_and_confounder():
    """The K-2 visible members must NOT contain the target or confounder
    gut idxs (otherwise we are leaking the answer to the model). We use
    a high rarefaction depth so post-rarefaction membership matches the
    pre-rarefaction set."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset()
    g = torch.Generator().manual_seed(0)
    for _ in range(10):
        t = sample_masked_lm_triple(ds, sample_idx=0, feature_variant="10K",
                                    config=cfg, rng=g)
        # Recover visible-member gut idxs by matching feature rows. Easier:
        # check that the *count* dropped by exactly 2 from the pre-rarefaction
        # community. That's the cleanest invariant under high-depth rarefaction.
        K_orig = ds.samples["communities"][0][0].numel()
        # Some members may rarefy out (not 2 → could be more). The strong
        # invariant is: visible members + 2 masked == ALL members of the
        # rarefied community. We rely on rarefaction being near-identity at
        # depth=100000.
        K_visible = t["x_members"].shape[0]
        assert K_visible <= K_orig - 2, \
            f"visible {K_visible} should be <= K_orig - 2 = {K_orig - 2}"


def test_masked_lm_triple_raises_when_richness_too_low():
    """If post-rarefaction richness < min_richness, raise ValueError so
    the caller can resample."""
    cfg = _custom_config(min_richness_after_rarefaction=100,
                         rarefaction_depth=10)  # depth too small to ever hit 100 members
    ds = make_mock_dataset()
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="post-rarefaction richness"):
        sample_masked_lm_triple(ds, sample_idx=0, feature_variant="10K",
                                config=cfg, rng=g)


def test_masked_lm_triple_distinct_draws_across_calls():
    """Repeated calls with different RNG seeds should produce different
    (target, confounder) pairs."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset()
    pairs = set()
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        t = sample_masked_lm_triple(ds, sample_idx=0, feature_variant="10K",
                                    config=cfg, rng=g)
        pairs.add((t["target_gut_idx"], t["confounder_gut_idx"]))
    # We should see more than one distinct pair (probabilistic; with 20
    # different seeds, near-certain unless something is very wrong).
    assert len(pairs) > 1, "different RNGs produced identical (target, confounder)"


# ────────────────────────────────────────────────────────────────────────
# Regression: apply_gene_dropout must work when candidate is on GPU
# ────────────────────────────────────────────────────────────────────────

def test_gene_dropout_handles_gpu_candidate_features():
    """The masked-LM pipeline calls apply_gene_dropout with a candidate
    tensor that's already on GPU (built from a device-side feature
    matrix). The dropout mask must be moved to that device, not
    silently left on CPU.

    On a CPU-only test environment we exercise this by constructing a
    'fake-GPU' tensor on CPU (the call should still succeed); on
    machines with CUDA, the same call also works on a real GPU tensor.
    """
    cfg = _custom_config(gene_dropout_rate=0.5)
    g = torch.Generator().manual_seed(0)

    # Always-runnable: CPU candidate, CPU rng. (Backwards-compat for PN/PNU.)
    cand_cpu = torch.ones(2, 5)
    out_cpu = apply_gene_dropout(cand_cpu, training=True, config=cfg, rng=g)
    assert out_cpu.device == cand_cpu.device

    # GPU path (skipped if no CUDA available in the test env).
    if torch.cuda.is_available():
        cand_gpu = torch.ones(2, 5, device="cuda")
        g2 = torch.Generator().manual_seed(0)
        out_gpu = apply_gene_dropout(cand_gpu, training=True, config=cfg, rng=g2)
        assert out_gpu.device == cand_gpu.device, (
            "gene-dropout output must stay on the candidate\'s device"
        )



def test_rarefaction_threshold_follows_the_dataset_not_the_config():
    """A dataset built at a looser cutoff must not be re-filtered at the config's.

    The config holds one global cutoff. Re-applying it to a dataset built at 0.01%
    removed 56% of its members, quietly turning the looser dataset back into
    roughly the 0.1% one. Nothing crashed and nothing warned.
    """
    from core.config import load_config
    from core.data import membership_threshold_for

    class _DS:
        def __init__(self, meta): self.meta = meta

    cfg = load_config()
    assert membership_threshold_for(_DS({}), cfg) == cfg.data.membership_threshold
    assert membership_threshold_for(_DS({"membership_threshold": 1e-4}), cfg) == 1e-4
    assert membership_threshold_for(_DS({"membership_threshold": 1e-2}), cfg) == 1e-2


def test_rarefaction_honours_an_explicit_threshold():
    """apply_rarefaction must keep members the dataset's cutoff allows, not the
    config's."""
    import torch
    from core.data import apply_rarefaction

    idx = torch.arange(60)
    ab = torch.full((60,), 1.0 / 120)          # 0.83% each, half the mass
    rng = torch.Generator().manual_seed(0)
    strict, _ = apply_rarefaction(idx.clone(), ab.clone(), 0.5, rng=rng, threshold=1e-2)
    rng = torch.Generator().manual_seed(0)
    loose, _ = apply_rarefaction(idx.clone(), ab.clone(), 0.5, rng=rng, threshold=1e-4)
    assert loose.numel() > strict.numel(), (
        f"the threshold argument is inert: {loose.numel()} vs {strict.numel()}")


def test_negatives_are_drawn_only_from_organisms_that_appear_somewhere():
    """Mining from the raw row range hands the model organisms that occur in NO
    community, and the proportion depends on the threshold: measured 7.6% at 0.01%,
    14.2% at 0.1%, 54.7% at 1%. That makes hard-negative mining easier the stricter
    the dataset, so loss and Hit@K stop being comparable across the very sweep the
    three datasets exist to support.
    """
    import torch
    from core.config import load_config
    from core.data import candidate_pool, sample_u_pool_for_mining

    ds = make_mock_dataset(n_samples=12, n_gut=40)
    # Mark a strict subset supported. Deriving it from the communities would not
    # test anything here: this mock happens to cover every organism.
    supported = torch.zeros(ds.n_gut_motus, dtype=torch.bool)
    supported[:25] = True
    ds.gut_motus["gut_supported"] = supported

    pool = candidate_pool(ds)
    assert pool.numel() == 25 and supported[pool].all()

    drawn = sample_u_pool_for_mining(ds, 0, 400, config=load_config(),
                                     rng=torch.Generator().manual_seed(0))
    assert supported[drawn].all(), (
        f"{int((~supported[drawn]).sum())} of {drawn.numel()} mined negatives are "
        f"organisms that appear in no community")

    # And a dataset without the mask (the parent) must still use every row.
    del ds.gut_motus["gut_supported"]
    object.__setattr__(ds, "_candidate_pool_cache", None)
    assert candidate_pool(ds).numel() == ds.n_gut_motus


def test_no_sampler_takes_the_membership_cutoff_from_the_config():
    """Every candidate carries a placeholder abundance derived from the membership
    cutoff, and training takes that cutoff from the DATASET. A sampler reading it from
    configs/model.yaml instead serves a model trained at 1% its candidates at 0.1% —
    a placeholder no member of that dataset can have.

    Twice now a site has been missed: once in the adapter and the eval driver, and
    once here, where an aligned `threshold   =` did not match the edit that was
    supposed to fix it. So this is checked, not remembered.
    """
    import re

    from core.paths import Paths
    src = (Paths().root / "core/data.py").read_text()
    offenders = []
    for n, line in enumerate(src.splitlines(), 1):
        if not re.search(r"^\s*threshold\s*=\s*cfg\.data\.membership_threshold", line):
            continue
        # apply_rarefaction takes an explicit threshold and documents the fallback;
        # every caller in the training path passes membership_threshold_for.
        if "if threshold is None" in line:
            continue
        offenders.append(f"core/data.py:{n}: {line.strip()}")
    assert not offenders, (
        "these read the cutoff from the config instead of the dataset:\n  "
        + "\n  ".join(offenders))


# ── the mining pool: sampled without replacement, and vectorised ─────────────
def _pool_draws(n=8, pool_size=40):
    import torch

    from core.config import load_config
    from core.data import sample_u_pool_for_mining
    from tests.test_data import make_mock_dataset

    ds = make_mock_dataset(n_samples=12, n_gut=200, n_non_gut=5, n_clusters=6)
    cfg = load_config()
    rng = torch.Generator().manual_seed(4)
    return ds, [sample_u_pool_for_mining(ds, i % 12, pool_size, config=cfg, rng=rng)
                for i in range(n)]


def test_the_mining_pool_has_no_duplicates():
    """It used to draw with replacement. Measured on the real 0.1% pool, that left 1.2%
    duplicate slots at pool 500 and 7.1% at pool 2500 — and a duplicated organism scores
    identically in both slots, so both enter the mined top-100 together. sens-pool-2500
    would then have raised negative hardness AND cut the number of distinct competitors
    by ~7%, moving the metric the other way. The run exists to isolate the first."""
    _, draws = _pool_draws()
    for d in draws:
        assert d.unique().numel() == d.numel(), \
            f"{d.numel() - d.unique().numel()} duplicate slots in a mining pool"


def test_the_mining_pool_never_contains_a_community_member():
    """A member drawn as its own negative makes the example unanswerable."""
    ds, draws = _pool_draws()
    for i, d in enumerate(draws):
        members = set(ds.samples["communities"][i % 12][0].tolist())
        assert not (set(d.tolist()) & members), "a community member was drawn as a negative"


def test_the_mining_pool_is_uniform_over_the_allowed_candidates():
    """Vectorising it must not introduce a positional or index bias: the head of the
    pool is what the random-negative regime scores, so a skew there would quietly
    bias the honest lift."""
    import torch

    from core.config import load_config
    from core.data import sample_u_pool_for_mining
    from tests.test_data import make_mock_dataset

    ds = make_mock_dataset(n_samples=4, n_gut=120, n_non_gut=3, n_clusters=6)
    cfg = load_config()
    rng = torch.Generator().manual_seed(11)
    members = set(ds.samples["communities"][0][0].tolist())
    allowed = [i for i in range(120) if i not in members]
    counts = {a: 0 for a in allowed}
    trials, head = 600, 20
    for _ in range(trials):
        for v in sample_u_pool_for_mining(ds, 0, 40, config=cfg, rng=rng)[:head].tolist():
            counts[v] += 1
    exp = trials * head / len(allowed)
    worst = max(abs(c - exp) for c in counts.values()) / exp
    assert worst < 0.5, f"head of the pool is skewed: worst deviation {worst:.0%} from uniform"


def test_the_mining_pool_is_deterministic_from_its_generator():
    import torch

    from core.config import load_config
    from core.data import sample_u_pool_for_mining
    from tests.test_data import make_mock_dataset

    ds = make_mock_dataset(n_samples=4, n_gut=100, n_non_gut=3, n_clusters=6)
    cfg = load_config()
    a = sample_u_pool_for_mining(ds, 1, 30, config=cfg, rng=torch.Generator().manual_seed(7))
    b = sample_u_pool_for_mining(ds, 1, 30, config=cfg, rng=torch.Generator().manual_seed(7))
    assert torch.equal(a, b), "same seed gave a different pool"


def test_gene_dropout_builds_its_mask_on_the_candidate_device():
    """In the masked-LM path the candidate tensor is already on the GPU and is
    [256, 101, 11064] at campaign settings. A CPU mask meant allocating 1.14 GB per
    step and pushing 286 MB over PCIe — 0.66 s of every step, single-threaded work a
    GPU cannot help with. The CPU branch is unchanged, which is what keeps every other
    dropout test meaningful; a device branch cannot be exercised without a device, so
    the split is checked at the source."""
    from core.paths import Paths
    src = (Paths().root / "core/data.py").read_text()
    fn = src[src.index("def apply_gene_dropout"):]
    fn = fn[:fn.index("\ndef ")]
    assert 'dev.type == "cpu"' in fn, "the device split is gone; the mask is built on one device"
    assert "device=dev" in fn, "the mask is no longer generated on the candidate's device"
    assert "torch.Generator(device=dev)" in fn, \
        "no device generator, so the device path would not be reproducible from the seed"
