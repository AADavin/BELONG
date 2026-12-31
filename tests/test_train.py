"""Tests for core/train_mlm.py — masked-LM batch sampling + mining."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from core.data import sample_masked_lm_triple
from core.model import build_model
from core.train import (
    MaskedLMBatch,
    build_masked_lm_candidates,
    collate_masked_lm_triples,
    mine_top_k_negatives,
    sample_masked_lm_batch,
    score_cooccurrence_on_masked_lm_batch,
    train_masked_lm,
    train_one_epoch_mlm,
    validate_mlm,
)
from tests.test_data import _custom_config, make_mock_dataset


# ────────────────────────────────────────────────────────────────────────
# collate_masked_lm_triples
# ────────────────────────────────────────────────────────────────────────

def _make_batch_of_triples(n=3, depth=100000):
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=depth)
    ds = make_mock_dataset()
    g = torch.Generator().manual_seed(0)
    triples = [
        sample_masked_lm_triple(ds, i, feature_variant="10K", config=cfg, rng=g)
        for i in range(n)
    ]
    return ds, cfg, triples


def test_collate_shapes_and_padding():
    """Variable-K-2 communities are right-padded with zeros + a per-row
    mask records valid positions."""
    _, _, triples = _make_batch_of_triples(n=3)
    out = collate_masked_lm_triples(triples)

    K_max = max(t["x_members"].shape[0] for t in triples)
    in_dim = triples[0]["x_members"].shape[1]
    B = len(triples)

    assert out["x_members"].shape == (B, K_max, in_dim)
    assert out["x_member_mask"].shape == (B, K_max)
    assert out["x_member_mask"].dtype == torch.bool
    assert out["x_global"].shape == (B, 1)
    assert out["target_gut_idxs"].shape == (B,)
    assert out["target_gut_idxs"].dtype == torch.long
    assert out["confounder_gut_idxs"].shape == (B,)
    assert out["sample_idxs"].shape == (B,)


def test_collate_mask_marks_real_positions_only():
    """Each row's mask matches the original (K-2) of its triple."""
    _, _, triples = _make_batch_of_triples(n=3)
    out = collate_masked_lm_triples(triples)
    for i, t in enumerate(triples):
        K_i = t["x_members"].shape[0]
        # First K_i positions are valid; the rest is padding.
        assert out["x_member_mask"][i, :K_i].all()
        assert (~out["x_member_mask"][i, K_i:]).all()
        # Padded x_members rows are zero.
        if K_i < out["x_members"].shape[1]:
            assert torch.equal(
                out["x_members"][i, K_i:],
                torch.zeros(out["x_members"].shape[1] - K_i, out["x_members"].shape[2],
                            dtype=out["x_members"].dtype),
            )


def test_collate_empty_raises():
    with pytest.raises(ValueError):
        collate_masked_lm_triples([])


# ────────────────────────────────────────────────────────────────────────
# build_masked_lm_candidates
# ────────────────────────────────────────────────────────────────────────

def test_build_candidates_target_first_and_correct_features():
    """Column 0 of the candidate tensor is the target's features +
    placeholder log-abundance; columns 1..K_neg are the mined negatives'
    features. Gene-dropout off in this test (training=False)."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset()
    feat_matrix = ds.features["10K"]                                # [n_motus, 5]

    B, K_neg = 2, 3
    target_gut = torch.tensor([0, 1], dtype=torch.long)
    mined_neg = torch.tensor([[2, 3, 4], [5, 6, 0]], dtype=torch.long)

    out = build_masked_lm_candidates(
        target_gut, mined_neg, feat_matrix,
        training=False, config=cfg,
    )                                                               # [B, K_neg+1, n_feat+1]
    assert out.shape == (B, K_neg + 1, 5 + 1)

    # Column 0 features must equal the target's row of feat_matrix
    # (training=False ⇒ no gene-dropout).
    assert torch.equal(out[0, 0, :5], feat_matrix[0])
    assert torch.equal(out[1, 0, :5], feat_matrix[1])

    # Negatives in order they were passed in.
    for b in range(B):
        for c in range(K_neg):
            row = mined_neg[b, c].item()
            assert torch.equal(out[b, c + 1, :5], feat_matrix[row]), \
                f"batch {b} negative {c}: features mismatch"

    # Log-abundance slot is the same constant placeholder for ALL candidates.
    placeholder = out[0, 0, -1].item()
    assert torch.allclose(out[..., -1], torch.full_like(out[..., -1], placeholder))


def test_build_candidates_gene_dropout_only_in_training():
    """Gene-dropout is applied per-position in candidate features when
    training=True; not when training=False."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000,
                         gene_dropout_rate=0.5)
    ds = make_mock_dataset()
    feat_matrix = ds.features["10K"]
    target_gut = torch.tensor([0, 1], dtype=torch.long)
    mined_neg  = torch.tensor([[2, 3, 4], [5, 6, 0]], dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    train_out = build_masked_lm_candidates(
        target_gut, mined_neg, feat_matrix,
        training=True, config=cfg, rng=g,
    )
    eval_out = build_masked_lm_candidates(
        target_gut, mined_neg, feat_matrix,
        training=False, config=cfg,
    )
    # eval_out must equal the un-dropped features.
    assert torch.equal(eval_out[..., :5], feat_matrix[
        torch.cat([target_gut.unsqueeze(1), mined_neg], dim=1)
    ])
    # train_out features should differ from eval_out for at least one position
    # (with dropout_rate=0.5 and many positions, near-certain).
    assert not torch.equal(train_out[..., :5], eval_out[..., :5])


# ────────────────────────────────────────────────────────────────────────
# mine_top_k_negatives
# ────────────────────────────────────────────────────────────────────────

def test_mine_top_k_returns_correct_shape_and_subset_of_pool():
    """The mined idxs are a subset of the pool, of the right shape."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset()
    model = build_model(in_dim=5 + 1, config=cfg)
    model.eval()

    # Build a tiny ctx by encoding 2 random communities.
    triples = [
        sample_masked_lm_triple(ds, i, feature_variant="10K", config=cfg,
                                rng=torch.Generator().manual_seed(i))
        for i in range(2)
    ]
    coll = collate_masked_lm_triples(triples)
    with torch.no_grad():
        ctx = model.encode_community(
            coll["x_members"], coll["x_global"],
            member_mask=coll["x_member_mask"],
        )

    # Pool of 6 candidates per community, mine top 3.
    pool = torch.tensor([
        [0, 1, 2, 3, 4, 5],
        [6, 0, 1, 2, 3, 4],
    ], dtype=torch.long)
    feat_dev = ds.features["10K"]                       # CPU; model is also on CPU
    mined = mine_top_k_negatives(
        model, ctx, pool, feat_dev,
        k_neg=3, chunk_size=2, config=cfg,
    )
    assert mined.shape == (2, 3)
    assert mined.dtype == torch.long
    for b in range(2):
        for c in range(3):
            assert mined[b, c].item() in pool[b].tolist(), \
                f"mined idx {mined[b, c].item()} not in pool {pool[b].tolist()}"


def test_mine_top_k_orders_by_score():
    """The first column of the mined output has the highest score in
    its community's pool."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset()
    model = build_model(in_dim=5 + 1, config=cfg)
    model.eval()
    triples = [
        sample_masked_lm_triple(ds, 0, feature_variant="10K", config=cfg,
                                rng=torch.Generator().manual_seed(s))
        for s in range(3)
    ]
    coll = collate_masked_lm_triples(triples)
    with torch.no_grad():
        ctx = model.encode_community(
            coll["x_members"], coll["x_global"],
            member_mask=coll["x_member_mask"],
        )

    pool = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6],
        [6, 0, 1, 2, 3, 4, 5],
        [3, 4, 5, 6, 0, 1, 2],
    ], dtype=torch.long)
    feat_dev = ds.features["10K"]

    # Recover the full per-pool scores by setting k_neg = pool size.
    full_mined = mine_top_k_negatives(
        model, ctx, pool, feat_dev,
        k_neg=pool.shape[1], chunk_size=2, config=cfg,
    )
    # The first column of full_mined is the top-1 by score for each
    # community. Re-score independently and assert agreement.
    import math
    threshold = cfg.data.membership_threshold
    log_offset = cfg.data.abundance_log_offset
    cand_log = math.log(threshold + log_offset)

    with torch.no_grad():
        feats = feat_dev.index_select(0, pool.reshape(-1)).reshape(*pool.shape, -1)
        log_slot = torch.full((*pool.shape, 1), cand_log, dtype=feats.dtype)
        x_cand = torch.cat([feats, log_slot], dim=-1)
        scores = model.score_candidate(ctx, x_cand)         # [B, M]
    expected_top = pool.gather(1, scores.argmax(dim=1, keepdim=True)).squeeze(1)
    assert torch.equal(full_mined[:, 0], expected_top)


def test_mine_top_k_validates_k_neg_le_pool():
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset()
    model = build_model(in_dim=5 + 1, config=cfg)
    triples = [
        sample_masked_lm_triple(ds, 0, feature_variant="10K", config=cfg,
                                rng=torch.Generator().manual_seed(0))
    ]
    coll = collate_masked_lm_triples(triples)
    with torch.no_grad():
        ctx = model.encode_community(
            coll["x_members"], coll["x_global"],
            member_mask=coll["x_member_mask"],
        )
    pool = torch.tensor([[0, 1, 2]], dtype=torch.long)
    with pytest.raises(ValueError, match="k_neg"):
        mine_top_k_negatives(
            model, ctx, pool, ds.features["10K"],
            k_neg=4, chunk_size=2, config=cfg,
        )


# ────────────────────────────────────────────────────────────────────────
# sample_masked_lm_batch — end-to-end
# ────────────────────────────────────────────────────────────────────────

def test_sample_masked_lm_batch_basic_shapes():
    """End-to-end: sample 2 communities, mine 3 negatives, build batch."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset(n_samples=4, n_gut=10)
    model = build_model(in_dim=5 + 1, config=cfg)
    model.train()
    g = torch.Generator().manual_seed(0)

    batch = sample_masked_lm_batch(
        ds, sample_idxs=list(range(4)),
        model=model,
        batch_size=2, k_neg=3,
        mining_pool_size=5, mining_chunk_size=2,
        feature_variant="10K", training=True,
        config=cfg, rng=g,
    )

    assert isinstance(batch, MaskedLMBatch)
    B, K_neg = 2, 3
    assert batch.x_members.dim() == 3 and batch.x_members.shape[0] == B
    assert batch.x_member_mask.shape == batch.x_members.shape[:2]
    assert batch.x_global.shape == (B, 1)
    assert batch.x_candidates.shape[0] == B
    assert batch.x_candidates.shape[1] == K_neg + 1            # target + negatives
    assert batch.x_candidates.shape[2] == 5 + 1                 # n_features + log-abund
    assert batch.target_gut_idxs.shape == (B,)
    assert batch.confounder_gut_idxs.shape == (B,)
    assert batch.mined_neg_gut_idxs.shape == (B, K_neg)
    assert batch.sample_idxs.shape == (B,)


def test_sample_masked_lm_batch_negatives_disjoint_from_community_and_target():
    """Mined negatives must be gut mOTUs that are NOT in the source
    community (sample_u_pool_for_mining enforces this), and trivially
    distinct from the target."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset(n_samples=4, n_gut=15)
    model = build_model(in_dim=5 + 1, config=cfg)
    model.train()
    g = torch.Generator().manual_seed(0)

    batch = sample_masked_lm_batch(
        ds, sample_idxs=list(range(4)),
        model=model,
        batch_size=3, k_neg=2,
        mining_pool_size=4, mining_chunk_size=2,
        feature_variant="10K", training=True,
        config=cfg, rng=g,
    )
    for b in range(3):
        s_idx = int(batch.sample_idxs[b].item())
        community_members = set(int(x) for x in ds.samples["communities"][s_idx][0].tolist())
        target = int(batch.target_gut_idxs[b].item())
        assert target in community_members, "target must be a real community member"
        for c in range(2):
            neg = int(batch.mined_neg_gut_idxs[b, c].item())
            assert neg not in community_members, \
                f"mined neg {neg} is in community {s_idx} ({community_members})"
            assert neg != target, "mined neg must differ from target"


def test_sample_masked_lm_batch_target_features_match_target_gut_idx():
    """The target column (column 0) of x_candidates must contain the
    feature row of target_gut_idxs[b], modulo gene-dropout (training=False
    in this test to make the equality exact)."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000,
                         gene_dropout_rate=0.0)
    ds = make_mock_dataset(n_samples=4, n_gut=12)
    model = build_model(in_dim=5 + 1, config=cfg)
    model.eval()
    g = torch.Generator().manual_seed(0)

    batch = sample_masked_lm_batch(
        ds, sample_idxs=list(range(4)),
        model=model,
        batch_size=2, k_neg=2,
        mining_pool_size=5, mining_chunk_size=2,
        feature_variant="10K", training=False,
        config=cfg, rng=g,
    )
    feat_matrix = ds.features["10K"]
    for b in range(2):
        target_idx = int(batch.target_gut_idxs[b].item())
        # Column 0, all but the last (log-abundance) slot.
        target_features = batch.x_candidates[b, 0, :-1]
        assert torch.equal(target_features, feat_matrix[target_idx])


def test_sample_masked_lm_batch_validates_arguments():
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset()
    model = build_model(in_dim=5 + 1, config=cfg)
    with pytest.raises(ValueError, match="batch_size"):
        sample_masked_lm_batch(
            ds, sample_idxs=[0, 1], model=model,
            batch_size=0, k_neg=2,
            mining_pool_size=4, mining_chunk_size=2,
            feature_variant="10K", training=True, config=cfg,
        )
    with pytest.raises(ValueError, match="k_neg"):
        sample_masked_lm_batch(
            ds, sample_idxs=[0, 1], model=model,
            batch_size=2, k_neg=0,
            mining_pool_size=4, mining_chunk_size=2,
            feature_variant="10K", training=True, config=cfg,
        )
    with pytest.raises(ValueError, match="empty"):
        sample_masked_lm_batch(
            ds, sample_idxs=[], model=model,
            batch_size=2, k_neg=2,
            mining_pool_size=4, mining_chunk_size=2,
            feature_variant="10K", training=True, config=cfg,
        )


def test_sample_masked_lm_batch_does_not_leave_model_in_eval():
    """Mining flips the model to eval; the function must restore train
    mode if the caller had it on."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset(n_samples=4, n_gut=12)
    model = build_model(in_dim=5 + 1, config=cfg)

    model.train()
    sample_masked_lm_batch(
        ds, sample_idxs=list(range(4)), model=model,
        batch_size=2, k_neg=2, mining_pool_size=4, mining_chunk_size=2,
        feature_variant="10K", training=True, config=cfg,
    )
    assert model.training, "model.train() should still be on after batch sampling"

    model.eval()
    sample_masked_lm_batch(
        ds, sample_idxs=list(range(4)), model=model,
        batch_size=2, k_neg=2, mining_pool_size=4, mining_chunk_size=2,
        feature_variant="10K", training=False, config=cfg,
    )
    assert not model.training, "model.eval() should still be on after batch sampling"


def test_sample_masked_lm_batch_padding_consistent_with_visible_count():
    """For each row, x_member_mask[b].sum() must equal the row's K-2."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset(n_samples=6, n_gut=12)
    model = build_model(in_dim=5 + 1, config=cfg)
    g = torch.Generator().manual_seed(0)
    batch = sample_masked_lm_batch(
        ds, sample_idxs=list(range(6)), model=model,
        batch_size=4, k_neg=2, mining_pool_size=5, mining_chunk_size=2,
        feature_variant="10K", training=True, config=cfg, rng=g,
    )
    for b in range(4):
        K_visible = int(batch.x_member_mask[b].sum().item())
        # Original community size, minus rarefaction loss, minus 2 (target + confounder).
        K_orig = ds.samples["communities"][int(batch.sample_idxs[b].item())][0].numel()
        assert 1 <= K_visible <= K_orig - 2, \
            f"visible {K_visible} outside [1, K_orig-2={K_orig-2}]"


# ────────────────────────────────────────────────────────────────────────
# train_one_epoch_mlm + validate_mlm + train_masked_lm
# ────────────────────────────────────────────────────────────────────────

def _replace_training(cfg, **overrides):
    """Frozen-dataclass-safe override of cfg.training."""
    import dataclasses
    return dataclasses.replace(cfg, training=dataclasses.replace(
        cfg.training, **overrides,
    ))


def _make_train_setup(n_samples=20, n_gut=15):
    """Build a tiny dataset + model + optimizer wired for masked-LM."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    cfg = _replace_training(cfg,
        max_epochs=2, train_batches_per_epoch=1, batch_size=4,
        validation_every_k_epochs=1, lr_scheduler_patience=0,
        early_stopping_patience_m=5,
    )
    ds = make_mock_dataset(n_samples=n_samples, n_gut=n_gut)
    ds.splits["fold_assignment"] = torch.tensor([0, 1] * (n_samples // 2))
    model = build_model(in_dim=5 + 1, config=cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return cfg, ds, model, optimizer


def test_train_one_epoch_mlm_decreases_loss_on_repeated_batches():
    """One epoch ≠ convergence, but the loss function should at least
    decrease the loss in expectation when we keep updating on the same
    fixed batch."""
    cfg, ds, model, optimizer = _make_train_setup()
    rng = torch.Generator().manual_seed(0)

    losses = []
    for _ in range(5):
        out = train_one_epoch_mlm(
            model, ds, optimizer,
            train_idxs=list(range(0, 20, 2)),
            k_neg=3, mining_pool_size=4, mining_chunk_size=2,
            feature_variant="10K", config=cfg, rng=rng,
        )
        losses.append(out["mean_loss"])
    # Last loss should be at most the first (allow noise; we are not
    # converging, just verifying gradient flow does something useful).
    assert losses[-1] <= losses[0] + 0.5,         f"loss did not improve over 5 epochs: {losses}"


def test_train_one_epoch_mlm_returns_diagnostics():
    """The return dict carries mean_loss + each component's mean_X key."""
    cfg, ds, model, optimizer = _make_train_setup()
    out = train_one_epoch_mlm(
        model, ds, optimizer,
        train_idxs=list(range(0, 20, 2)),
        k_neg=3, mining_pool_size=4, mining_chunk_size=2,
        feature_variant="10K", config=cfg,
        rng=torch.Generator().manual_seed(0),
    )
    for k in ("mean_loss", "mean_target_score", "mean_max_neg_score",
              "mean_margin", "mean_hit_at_1", "mean_hit_at_10", "mean_mrr"):
        assert k in out, f"missing diagnostic: {k}"


def test_validate_mlm_runs_under_no_grad():
    """Validation must not leave grads on the parameters."""
    cfg, ds, model, _ = _make_train_setup()
    # Zero-out any pre-existing grads.
    for p in model.parameters():
        p.grad = None
    out = validate_mlm(
        model, ds, val_idxs=list(range(1, 20, 2)),
        k_neg=3, mining_pool_size=4, mining_chunk_size=2,
        val_batches=1, feature_variant="10K", config=cfg,
        rng=torch.Generator().manual_seed(0),
    )
    assert "mean_loss" in out
    # No grads after validate.
    for p in model.parameters():
        assert p.grad is None, "validate_mlm should not produce gradients"


def test_train_masked_lm_smoke_runs_and_returns_summary():
    """End-to-end smoke: 2 epochs on a toy dataset; the driver returns
    the documented summary dict and produces a finite val loss."""
    cfg, ds, _, _ = _make_train_setup()
    result = train_masked_lm(
        "CA-1L-d256", ds, fold=1,
        k_neg=3, mining_pool_size=4, mining_chunk_size=2,
        feature_variant="10K",
        short_log=True, val_batches=1,
        config=cfg,
    )
    for k in ("best_val_loss", "best_val_hit_at_10",
              "best_epoch", "epochs_run", "checkpoint_path"):
        assert k in result, f"missing summary key: {k}"
    assert result["epochs_run"] == 2
    import math
    assert math.isfinite(result["best_val_loss"])
    # K_neg=3 < 10 ⇒ Hit@10 saturates at 1.0 (per masked_lm.py docs).
    assert result["best_val_hit_at_10"] == 1.0


# ────────────────────────────────────────────────────────────────────────
# Phase 5: co-occurrence baseline + lifts
# ────────────────────────────────────────────────────────────────────────

def test_score_cooccurrence_on_masked_lm_batch_shape_and_target_first():
    """The returned tensor has shape [B, K_neg+1] and column 0 is the
    target's co-occurrence score (which can be ≥, =, or ≤ neg scores depending
    on data; we only check shape and column ordering here)."""
    from core.baselines import CooccurrenceCommunityAverage
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset(n_samples=8, n_gut=12)
    train_communities = [ds.samples["communities"][i] for i in (0, 2, 4, 6)]
    cooc = CooccurrenceCommunityAverage().fit(train_communities, ds.n_gut_motus)

    model = build_model(in_dim=5 + 1, config=cfg)
    model.eval()
    batch = sample_masked_lm_batch(
        ds, [1, 3, 5, 7], model=model, batch_size=2,
        k_neg=3, mining_pool_size=4, mining_chunk_size=2,
        feature_variant="10K", training=False, config=cfg,
        rng=torch.Generator().manual_seed(0),
    )
    out = score_cooccurrence_on_masked_lm_batch(batch, cooc)
    assert out.shape == (2, 4), f"expected (2, 4), got {tuple(out.shape)}"
    assert out.dtype == torch.float32
    # Column 0 corresponds to target_gut_idxs; verify by re-scoring directly.
    for b in range(2):
        msk = batch.x_member_mask[b]
        community = batch.visible_gut_idxs[b][msk]
        target = batch.target_gut_idxs[b:b+1]
        expected_target_score = cooc.score_community(community, target)[0].item()
        assert abs(out[b, 0].item() - expected_target_score) < 1e-6


def test_validate_mlm_with_cooccurrence_returns_lifts_and_baseline_keys():
    from core.baselines import CooccurrenceCommunityAverage
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset(n_samples=10, n_gut=15)
    train_communities = [ds.samples["communities"][i] for i in (0, 2, 4, 6, 8)]
    cooc = CooccurrenceCommunityAverage().fit(train_communities, ds.n_gut_motus)
    model = build_model(in_dim=5 + 1, config=cfg)
    model.eval()
    out = validate_mlm(
        model, ds, val_idxs=[1, 3, 5, 7, 9],
        k_neg=3, mining_pool_size=4, mining_chunk_size=2,
        val_batches=1, feature_variant="10K", config=cfg,
        rng=torch.Generator().manual_seed(0),
        cooccurrence_baseline=cooc,
    )
    # All baseline + lift keys present and finite.
    for k in ("mean_baseline_hit_at_1", "mean_baseline_hit_at_10",
              "mean_baseline_mrr", "mean_baseline_margin"):
        assert k in out, f"missing baseline key: {k}"
    for k in ("lift_hit_at_1", "lift_hit_at_10", "lift_mrr"):
        assert k in out, f"missing lift key: {k}"
        # Lifts may be 0.0 (when model gets nothing) or NaN (when baseline
        # is 0), but never negative.
        v = out[k]
        if v == v:  # not NaN
            assert v >= 0.0, f"{k} should be >= 0, got {v}"


def test_validate_mlm_without_cooccurrence_omits_baseline_keys():
    """Backward-compat: when cooccurrence_baseline is None (default), the
    result dict should NOT contain baseline / lift keys."""
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset(n_samples=10, n_gut=15)
    model = build_model(in_dim=5 + 1, config=cfg)
    out = validate_mlm(
        model, ds, val_idxs=[1, 3, 5, 7, 9],
        k_neg=3, mining_pool_size=4, mining_chunk_size=2,
        val_batches=1, feature_variant="10K", config=cfg,
        rng=torch.Generator().manual_seed(0),
        # cooccurrence_baseline=None  (default)
    )
    for k in ("mean_baseline_hit_at_10", "lift_hit_at_10", "lift_mrr"):
        assert k not in out, f"baseline key {k} unexpected when the baseline is None"


def test_score_cooccurrence_uses_visible_members_only():
    """The co-occurrence scoring must use the K-2 *visible* members, not the
    full pre-mask community. Verify by checking the rows of
    visible_gut_idxs[b] (under the mask) exclude target & confounder."""
    from core.baselines import CooccurrenceCommunityAverage
    cfg = _custom_config(min_richness_after_rarefaction=3,
                         rarefaction_depth=100000)
    ds = make_mock_dataset(n_samples=8, n_gut=12)
    train_communities = [ds.samples["communities"][i] for i in (0, 2, 4, 6)]
    cooc = CooccurrenceCommunityAverage().fit(train_communities, ds.n_gut_motus)
    model = build_model(in_dim=5 + 1, config=cfg)
    model.eval()
    batch = sample_masked_lm_batch(
        ds, [1, 3, 5, 7], model=model, batch_size=2,
        k_neg=3, mining_pool_size=4, mining_chunk_size=2,
        feature_variant="10K", training=False, config=cfg,
        rng=torch.Generator().manual_seed(0),
    )
    for b in range(2):
        msk = batch.x_member_mask[b]
        visible = set(int(x) for x in batch.visible_gut_idxs[b][msk].tolist())
        target = int(batch.target_gut_idxs[b].item())
        confounder = int(batch.confounder_gut_idxs[b].item())
        assert target not in visible,             f"target {target} leaked into visible {visible}"
        assert confounder not in visible,             f"confounder {confounder} leaked into visible {visible}"



def test_candidate_placeholder_abundance_follows_the_dataset():
    """Every candidate carries a placeholder abundance. It must be the DATASET's
    membership cutoff, not the config's.

    On a dataset built at 1% the config value (0.1%) presents every candidate at an
    abundance no member can have, a tenfold mismatch that differs per dataset and so
    is not comparable across the sweep. Target and negatives share the value, so it
    is not a label leak; it is a systematic train/serve mismatch.
    """
    import inspect
    import torch
    from core.train import build_masked_lm_candidates, mine_top_k_negatives

    for fn in (build_masked_lm_candidates, mine_top_k_negatives):
        assert "threshold" in inspect.signature(fn).parameters, (
            f"{fn.__name__} cannot be told the dataset's cutoff")

    cfg, ds, model, _ = _make_train_setup()
    feats = ds.features_on(torch.device("cpu"), "10K")
    tgt = torch.zeros(2, dtype=torch.long)
    negs = torch.ones(2, 3, dtype=torch.long)
    lo = build_masked_lm_candidates(tgt, negs, feats, training=False, config=cfg,
                                    rng=torch.Generator().manual_seed(0), threshold=1e-4)
    hi = build_masked_lm_candidates(tgt, negs, feats, training=False, config=cfg,
                                    rng=torch.Generator().manual_seed(0), threshold=1e-2)
    assert not torch.equal(lo[..., -1], hi[..., -1]), (
        "the threshold argument is inert: the placeholder abundance did not change")


# ── the two validation regimes ──────────────────────────────────────────────
def _two_batches(random_set: bool, perturb: bool):
    """The negatives from a fresh model and from a perturbed one, same RNG seed.

    `random_set=True` reads the unmined head of the pool, `False` the mined top-k.
    """
    import copy

    import torch

    from core.config import load_config
    from core.model import build_model
    from core.train import sample_masked_lm_batch
    from tests.test_data import make_mock_dataset

    ds = make_mock_dataset(n_samples=24, n_gut=40, n_non_gut=6, n_clusters=8)
    cfg = load_config()
    torch.manual_seed(0)
    m1 = build_model(9, cfg).eval()
    m2 = copy.deepcopy(m1)
    if perturb:
        with torch.no_grad():
            for p in m2.parameters():
                p.add_(torch.randn_like(p) * 0.5)      # a visibly different model
    out = []
    for m in (m1, m2):
        out.append(sample_masked_lm_batch(
            ds, list(range(24)), model=m, batch_size=8, k_neg=4,
            mining_pool_size=12, mining_chunk_size=4, training=False, config=cfg,
            rng=torch.Generator().manual_seed(7), with_random_candidates=True,
        ))
    return [(b.random_neg_gut_idxs if random_set else b.mined_neg_gut_idxs) for b in out]


def test_random_negatives_do_not_depend_on_the_model():
    """The whole point of the second regime. If the negatives still moved with the
    model, the "fair" lift would be exactly as biased as the mined one, and nobody
    reading the number could tell."""
    import torch
    a, b = _two_batches(random_set=True, perturb=True)
    assert torch.equal(a, b), (
        "changing the model changed the random negatives, so they are not independent "
        "of it and lift_random_* is not a fair comparison")


def test_mined_negatives_do_depend_on_the_model():
    """The control. If this passed too, the test above would be passing because
    mining is broken rather than because the random draw is honest."""
    import torch
    a, b = _two_batches(random_set=False, perturb=True)
    assert not torch.equal(a, b), "mining ignored the model, so it is not mining"


def test_validation_reports_both_regimes_and_their_lifts():
    """A number nobody can see is a number nobody uses."""
    import torch

    from core.baselines import CooccurrenceCommunityAverage
    from core.config import load_config
    from core.model import build_model
    from core.train import validate_mlm
    from tests.test_data import make_mock_dataset

    ds = make_mock_dataset(n_samples=24, n_gut=40, n_non_gut=6, n_clusters=8)
    cfg = load_config()
    torch.manual_seed(0)
    model = build_model(9, cfg)
    base = CooccurrenceCommunityAverage().fit(
        [ds.samples["communities"][i] for i in range(24)], ds.n_gut_motus)
    out = validate_mlm(model, ds, list(range(24)), k_neg=4, mining_pool_size=12,
                       mining_chunk_size=4, val_batches=2, config=cfg,
                       rng=torch.Generator().manual_seed(3),
                       cooccurrence_baseline=base)
    for key in ("mean_hit_at_10", "mean_baseline_hit_at_10", "lift_hit_at_10",
                "mean_random_hit_at_10", "mean_random_baseline_hit_at_10",
                "lift_random_hit_at_10"):
        assert key in out, f"validate_mlm did not report {key}"


def test_the_baseline_cache_is_written_atomically():
    """16 of the 18 campaign runs share one dataset. Submitted together they all miss
    this cache, all fit it, and all write the same 2.8 GB path at once. torch.save is
    not atomic, so a job reading a half-written file gets a corrupt pickle and dies
    hours in, for a reason nothing in its log explains.

    Checked as source rather than by racing two processes: a race test that passes is
    not evidence, it just means the interleaving did not happen that run.
    """
    from core.paths import Paths
    src = (Paths().root / "core/train.py").read_text()
    i = src.index("baseline fitted in")
    window = src[i:i + 1200]
    assert "os.replace(" in window, (
        "the baseline cache is not written through an atomic rename; concurrent runs "
        "on one dataset can read a partially written file")
    assert ".tmp" in window, "no private temp name, so two writers can still collide"


def test_the_two_regimes_score_the_same_communities_and_targets():
    """The defect this replaced. The first version drew a SECOND batch for the random
    regime, so the two lifts were measured on disjoint community samples and the gap
    between them mixed the candidate-selection effect with community-draw noise —
    which is the one thing the comparison exists to isolate.

    Both candidate sets now come from one batch, so everything except how the
    negatives were chosen is held fixed.
    """
    import torch

    from core.config import load_config
    from core.model import build_model
    from core.train import sample_masked_lm_batch
    from tests.test_data import make_mock_dataset

    ds = make_mock_dataset(n_samples=24, n_gut=40, n_non_gut=6, n_clusters=8)
    cfg = load_config()
    torch.manual_seed(0)
    b = sample_masked_lm_batch(
        ds, list(range(24)), model=build_model(9, cfg).eval(), batch_size=8, k_neg=4,
        mining_pool_size=12, mining_chunk_size=4, training=False, config=cfg,
        rng=torch.Generator().manual_seed(7), with_random_candidates=True,
    )
    assert b.x_candidates_random is not None
    # same shape, and column 0 is the SAME target in both
    assert b.x_candidates_random.shape == b.x_candidates.shape
    assert torch.equal(b.x_candidates_random[:, 0], b.x_candidates[:, 0]), \
        "the two regimes are not scoring the same target"
    # and the negatives genuinely differ, or the pairing is vacuous
    assert not torch.equal(b.random_neg_gut_idxs, b.mined_neg_gut_idxs), \
        "mined and random negatives are identical, so there is nothing to compare"


def test_the_random_candidate_set_is_absent_unless_asked_for():
    """Training does not need it and should not pay for it."""
    import torch

    from core.config import load_config
    from core.model import build_model
    from core.train import sample_masked_lm_batch
    from tests.test_data import make_mock_dataset

    ds = make_mock_dataset(n_samples=24, n_gut=40, n_non_gut=6, n_clusters=8)
    cfg = load_config()
    torch.manual_seed(0)
    b = sample_masked_lm_batch(
        ds, list(range(24)), model=build_model(9, cfg).eval(), batch_size=8, k_neg=4,
        mining_pool_size=12, mining_chunk_size=4, training=True, config=cfg,
        rng=torch.Generator().manual_seed(7),
    )
    assert b.x_candidates_random is None and b.random_neg_gut_idxs is None


def test_selection_uses_the_metric_the_model_did_not_choose_the_negatives_for():
    """The most consequential defect of the review.

    `mean_hit_at_10` is scored against the 100 candidates the CURRENT model rates
    highest, so as the model improves its own exam gets harder and the number moves
    for reasons unrelated to quality. Measured on one trained checkpoint: 0.867
    self-mined against 0.969 on a random draw — and a real fold0-vs-fold1 comparison
    REVERSES sign between the two regimes, at the magnitude the ablations will be
    reported at. A smoke run selected epoch 0, an untrained model, because its own
    mined negatives were the easiest it would ever face.

    Checked as source: driving a real selection to the point of divergence needs a
    multi-epoch run on the real dataset, which no unit test should do.
    """
    from core.paths import Paths
    src = (Paths().root / "core/train.py").read_text()
    sel = src[src.index("sel_hit10 ="):src.index("if improved:")]
    assert "mean_random_hit_at_10" in sel, "selection is back on the mined metric"
    assert "mean_random_loss" in sel, "the tie-break is back on the mined loss"
    # The schedule must watch the SAME quantity the run is stopped and judged by.
    # It used to anneal on the loss while stopping used hit@10; when the loss drifts
    # down against a flat hit@10 the scheduler's patience resets forever, the LR never
    # halves, and early stopping kills the run at its full learning rate.
    # belong-gut-p001 fold 0 died that way: lr 1e-3 at the end, 0.9664, against
    # 0.9704-0.9738 for five other seeds on the same fold that got their halvings.
    assert "scheduler.step(sel_hit10)" in src, (
        "the LR schedule no longer steps on sel_hit10, the number selection and early "
        "stopping use. Two criteria means the run can die before the LR ever drops.")
    assert src.index("sel_hit10 =") < src.index("scheduler.step(sel_hit10)"), \
        "sel_hit10 must be computed before the scheduler step that consumes it"
    sched = src[src.index("scheduler = ReduceLROnPlateau"):
                src.index("scheduler = ReduceLROnPlateau") + 200]
    assert 'mode="max"' in sched, (
        "ReduceLROnPlateau is stepping on hit@10, where HIGHER is better, so mode must "
        "be max. On min it would halve the LR every time the model improved.")


def test_the_checkpoint_write_is_atomic():
    """Every job in this campaign ends by SIGKILL at the SLURM wall, and the launcher
    treats an existing checkpoint as a finished run — so a write interrupted mid-save
    would be indexed as complete and never resubmitted.

    Matched on the statements themselves, not a fixed-size window of source: two
    earlier versions of this test broke when unrelated keys were added to the
    checkpoint dict and pushed the rename past the window's end.
    """
    from core.paths import Paths
    src = (Paths().root / "core/train.py").read_text()
    assert "_tmp_ckpt = best_ckpt_path.with_name(" in src, \
        "no private temp name for the checkpoint write"
    assert "}, _tmp_ckpt)" in src, "the checkpoint is not saved to the temp name"
    assert "os.replace(_tmp_ckpt, best_ckpt_path)" in src, \
        "the checkpoint is not renamed into place, so a killed job can leave a partial file"
    assert src.index("}, _tmp_ckpt)") < src.index("os.replace(_tmp_ckpt"), \
        "the rename happens before the save"


def test_early_stopping_patience_is_counted_in_epochs():
    """It was decremented once per VALIDATION. At validation_every_k_epochs=5 that made
    a patience of 20 mean 100 epochs of no improvement — more than a 16 hour job can
    reach — so early stopping could never fire and the SLURM wall was the real rule."""
    from core.paths import Paths
    src = (Paths().root / "core/train.py").read_text()
    line = next(l for l in src.splitlines() if "patience_left -=" in l)
    assert "validation_every_k_epochs" in line, (
        f"patience is decremented per validation, not per epoch: {line.strip()!r}")


def test_the_candidate_tensor_is_not_round_tripped_through_the_cpu():
    """It was built on the model's device, pulled back to the CPU, and pushed straight
    up again by the training loop: 1.14 GB down and 1.14 GB up per step at campaign
    settings, roughly half of all host/device traffic, for nothing. Neither copy was
    pinned, so both were synchronous stalls.

    Checked at the source because on CPU — where every test runs — `.cpu()` and
    `.to(device)` are both no-ops, which is exactly why no test could ever have seen
    this. That is the point worth remembering, not the line."""
    from core.paths import Paths
    src = (Paths().root / "core/train.py").read_text()
    i = src.index("x_candidates_cpu =")
    line = src[i:src.index("\n", i)]
    assert ".cpu()" not in line, (
        f"the candidate tensor is copied back to the host: {line.strip()!r}. On CPU this "
        f"is invisible; on GPU it is 2.3 GB of pointless traffic per step.")


def test_early_stopping_cannot_be_configured_to_outrun_the_lr_schedule():
    """The first campaign stopped 17 of 18 runs at their first plateau having never
    dropped the learning rate: ReduceLROnPlateau needed (5+1) validations x 5 epochs =
    30 epochs of no improvement, and early stopping fired at 20. The config now
    refuses that combination rather than letting a whole campaign discover it."""
    import pytest

    from core.config import TrainingConfig

    common = dict(learning_rate=1e-3, weight_decay=0.0, grad_clip=1.0,
                  lr_scheduler_factor=0.5, random_seed=42,
                  max_epochs=1000, batch_size=32, train_batches_per_epoch=0)
    with pytest.raises(ValueError, match="before the learning rate ever drops"):
        TrainingConfig(lr_scheduler_patience=5, validation_every_k_epochs=5,
                       early_stopping_patience_m=20, **common)
    # one drop plus room to profit from it is fine
    TrainingConfig(lr_scheduler_patience=5, validation_every_k_epochs=5,
                   early_stopping_patience_m=70, **common)


def test_resume_loads_the_weights_and_applies_the_lr_scale():
    """Resuming at the SAME rate only rediscovers the plateau that stopped the run, so
    the scale is the point of the feature, not an extra. Adam's loaded state carries
    the old lr, so it has to be reapplied AFTER load_state_dict — otherwise the resume
    silently continues at the rate that plateaued."""
    import torch

    from core.paths import Paths
    src = (Paths().root / "core/train.py").read_text()
    blk = src[src.index("if resume_from is not None:", src.index("optimizer = torch.optim.Adam")):]
    blk = blk[:600]
    assert "load_state_dict" in blk, "the optimiser state is not restored"
    i_load, i_set = blk.index("load_state_dict"), blk.index('g["lr"]')
    assert i_set > i_load, (
        "the lr scale is applied BEFORE the optimiser state is loaded, so loading "
        "overwrites it and the resume continues at the rate that plateaued")


def test_a_resumed_run_says_so_in_its_checkpoint():
    """A resumed result must never be mistaken for a fresh one."""
    from core.paths import Paths
    src = (Paths().root / "core/train.py").read_text()
    for key in ("resumed_from", "resumed_from_epoch", "resume_lr_scale"):
        assert f'"{key}"' in src, f"the checkpoint does not record {key}"


# ── continuing a walltime-cut run ────────────────────────────────────────────
# Every job in this campaign has a 24h wall and several have been killed by it. The
# question these tests settle is whether continuing such a run gives the SAME
# trajectory as never stopping, because if it does not, "continued" and "trained" are
# two protocols in one table and the comparison is worthless. That is not a matter of
# opinion, so it is measured: train N epochs straight through, train N/2 and continue,
# and require the two to agree bit for bit.

def _continuation_config(max_epochs):
    import dataclasses as _dc
    # DROPOUT ON, deliberately. The default toy config uses 0.0, and with no dropout
    # the global torch RNG never advances -- so the equivalence test passed with the
    # `torch.set_rng_state` restore DELETED, while the real runs (model.dropout 0.3,
    # gene_dropout_rate 0.3) draw from it on every step. A fixture quieter than the
    # thing it stands for is a test that cannot see the bug.
    cfg = _custom_config(min_richness_after_rarefaction=3, rarefaction_depth=100000,
                         gene_dropout_rate=0.3)
    cfg = _dc.replace(cfg, model=_dc.replace(cfg.model, dropout=0.3))
    return _replace_training(cfg,
        max_epochs=max_epochs, train_batches_per_epoch=2, batch_size=4,
        validation_every_k_epochs=1, lr_scheduler_patience=0,
        early_stopping_patience_m=1000,     # never stop early: we are testing the path
    )


def _toy_ds():
    ds = make_mock_dataset(n_samples=20, n_gut=15)
    ds.splits["fold_assignment"] = torch.tensor([0, 1] * 10)
    return ds


def _weights(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model_state"]


def test_a_continued_run_is_the_same_trajectory_as_an_uninterrupted_one(tmp_path):
    """THE test for the feature. If this fails, do not continue runs.

    Six epochs straight through, against three-then-continue-three. Same weights, or
    the continuation silently started a new trajectory from old weights -- which is
    exactly what `--resume-from` does and why it is not the same flag.
    """
    from core.train import train_masked_lm

    straight = tmp_path / "straight"
    train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                    mining_chunk_size=2, feature_variant="10K", short_log=True,
                    val_batches=1, config=_continuation_config(6),
                    checkpoint_dir=straight)

    cut = tmp_path / "cut"
    train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                    mining_chunk_size=2, feature_variant="10K", short_log=True,
                    val_batches=1, config=_continuation_config(3),
                    checkpoint_dir=cut)
    out = train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                          mining_chunk_size=2, feature_variant="10K", short_log=True,
                          val_batches=1, config=_continuation_config(6),
                          checkpoint_dir=cut,
                          continue_from=cut / "toy_fold1_last.pt")

    a = _weights(straight / "toy_fold1_last.pt")
    b = _weights(cut / "toy_fold1_last.pt")
    assert set(a) == set(b)
    worst = max((a[k] - b[k]).abs().max().item() for k in a if a[k].is_floating_point())
    assert worst == 0.0, (
        f"a continued run diverged from an uninterrupted one by {worst:.3e}. Something "
        f"the loop carries across an epoch -- optimizer moments, the LR schedule's "
        f"plateau counter, the data-order RNG, dropout's RNG -- is not in _last.pt.")
    assert out["segments"] == 2, "the continuation did not record itself as a segment"
    assert out["epochs_run"] == 6, f"continued run ran {out['epochs_run']} epochs, not 6"


def test_continuing_resumes_the_epoch_count_rather_than_restarting_it(tmp_path):
    """A continuation that restarts at epoch 0 would retrain the epochs it already
    did and report twice the work, and every walltime-cut run would look converged."""
    from core.train import train_masked_lm
    cut = tmp_path / "cut"
    train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                    mining_chunk_size=2, feature_variant="10K", short_log=True,
                    val_batches=1, config=_continuation_config(3), checkpoint_dir=cut)
    first = torch.load(cut / "toy_fold1_last.pt", map_location="cpu",
                       weights_only=False)["epoch"]
    assert first == 2, f"three epochs should end at epoch index 2, got {first}"
    train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                    mining_chunk_size=2, feature_variant="10K", short_log=True,
                    val_batches=1, config=_continuation_config(5), checkpoint_dir=cut,
                    continue_from=cut / "toy_fold1_last.pt")
    after = torch.load(cut / "toy_fold1_last.pt", map_location="cpu",
                       weights_only=False)["epoch"]
    assert after == 4, f"continuing to max_epochs=5 should end at epoch 4, got {after}"


def test_continuing_from_a_best_checkpoint_is_refused(tmp_path):
    """`_best.pt` has no optimizer moments, no schedule and no RNG. Loading it as a
    continuation would restart all three while calling itself the same trajectory --
    the exact failure this feature exists to prevent, and it would look fine."""
    from core.train import train_masked_lm
    d = tmp_path / "run"
    train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                    mining_chunk_size=2, feature_variant="10K", short_log=True,
                    val_batches=1, config=_continuation_config(2), checkpoint_dir=d)
    with pytest.raises(SystemExit) as e:
        train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                        mining_chunk_size=2, feature_variant="10K", short_log=True,
                        val_batches=1, config=_continuation_config(4),
                        checkpoint_dir=d, continue_from=d / "toy_fold1_best.pt")
    assert "_last.pt" in str(e.value)


def test_continuing_into_a_different_model_is_refused(tmp_path):
    """Weights whose shapes happen to match load without complaint. A continuation
    that silently changes the architecture is a run nobody can describe."""
    from core.train import train_masked_lm
    d = tmp_path / "run"
    train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                    mining_chunk_size=2, feature_variant="10K", short_log=True,
                    val_batches=1, config=_continuation_config(2), checkpoint_dir=d)
    moved = _continuation_config(4)
    moved = dataclasses.replace(moved,
                                model=dataclasses.replace(moved.model, readout="mean"))
    with pytest.raises(SystemExit) as e:
        train_masked_lm("toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
                        mining_chunk_size=2, feature_variant="10K", short_log=True,
                        val_batches=1, config=moved, checkpoint_dir=d,
                        continue_from=d / "toy_fold1_last.pt")
    assert "readout" in str(e.value)


def test_the_all_data_fold_holds_its_monitor_slice_out():
    """The deliverable model trains on everything except a 2% slice. That slice must be
    genuinely held out: the LR schedule anneals on a plateau in held-out hit@10, and the
    five real folds only reached their best after several halvings. Monitor on data the
    model is training on and there is no plateau, the rate never drops, and the model
    meant to succeed them comes out worse than they are."""
    from core.folds import ALL_DATA_FOLD, split_fold
    ds = make_mock_dataset(n_samples=200, n_gut=15)
    ds.splits["fold_assignment"] = torch.zeros(200, dtype=torch.long)
    tr, va = split_fold(ds, ALL_DATA_FOLD)
    assert not (set(tr) & set(va)), "the monitor slice is being trained on"
    assert len(tr) + len(va) == 200, "communities were lost or double-counted"
    assert 0 < len(va) <= 200 // 25, f"monitor slice is {len(va)} of 200, expected ~2%"
    tr2, va2 = split_fold(ds, ALL_DATA_FOLD)
    assert (tr, va) == (tr2, va2), "the split is not reproducible across calls"


def test_a_real_fold_is_untouched_by_the_all_data_path():
    """0-4 must keep meaning exactly what they meant: a whole held-out study group."""
    from core.folds import split_fold
    ds = make_mock_dataset(n_samples=20, n_gut=15)
    ds.splits["fold_assignment"] = torch.tensor([0, 1] * 10)
    tr, va = split_fold(ds, 1)
    assert sorted(va) == [i for i in range(20) if i % 2 == 1]
    assert sorted(tr) == [i for i in range(20) if i % 2 == 0]


def test_continuation_restores_rng_states_on_cpu():
    """The continuation loader must move every saved RNG state to the CPU before
    restoring it.

    `torch.load(..., map_location=device)` puts the saved ByteTensors on the GPU with
    the weights, and `set_state` rejects anything but a CPU ByteTensor. On a laptop
    the device is the CPU, so the trajectory-equivalence tests above cannot see it;
    both continuations of a mean-bag ablation died on the cluster in under a minute
    with "RNG state must be a torch.ByteTensor". This reads the source, because the
    only honest runtime reproduction needs a GPU.
    """
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "core" / "train.py").read_text()
    restores = re.findall(r"set_rng_state(?:_all)?\((.*)\)|rng\.set_state\((.*)\)", src)
    calls = [a or b for a, b in restores if "_cont" in (a or b)]
    assert calls, "no continuation RNG restore found in core/train.py"
    for call in calls:
        assert ".cpu()" in call, f"RNG state restored without .cpu(): {call}"


def test_train_masked_lm_type_hints_resolve():
    import typing

    hints = typing.get_type_hints(train_masked_lm)
    assert "resume_from" in hints and "continue_from" in hints


def test_continuing_already_at_max_epochs_does_not_crash(tmp_path):
    """If _last.pt is already at max_epochs, continuing must return cleanly instead of
    crashing with UnboundLocalError on epoch."""
    d = tmp_path / "run"
    train_masked_lm(
        "toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
        mining_chunk_size=2, feature_variant="10K", short_log=True,
        val_batches=1, config=_continuation_config(2), checkpoint_dir=d,
    )
    out = train_masked_lm(
        "toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
        mining_chunk_size=2, feature_variant="10K", short_log=True,
        val_batches=1, config=_continuation_config(2), checkpoint_dir=d,
        continue_from=d / "toy_fold1_last.pt",
    )
    assert out["epochs_run"] == 2
    assert out["segments"] == 2


def test_in_memory_training_does_not_pollute_repo_baseline_cache(tmp_path):
    """Synthetic in-memory datasets must not write cache files into data/processed/baselines,
    while passing baseline_cache_dir explicitly writes the cache there."""
    from core.paths import Paths

    repo_cache = Paths().data_proc / "baselines"
    before = set(repo_cache.iterdir()) if repo_cache.exists() else set()
    train_masked_lm(
        "toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
        mining_chunk_size=2, feature_variant="10K", short_log=True,
        val_batches=1, config=_continuation_config(1),
    )
    after = set(repo_cache.iterdir()) if repo_cache.exists() else set()
    assert after == before

    explicit = tmp_path / "bl_cache"
    train_masked_lm(
        "toy", _toy_ds(), fold=1, k_neg=3, mining_pool_size=4,
        mining_chunk_size=2, feature_variant="10K", short_log=True,
        val_batches=1, config=_continuation_config(1),
        baseline_cache_dir=explicit,
    )
    assert list(explicit.glob("cooccurrence_*.pt"))
