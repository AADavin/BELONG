"""Tests for core/eval.py — the end-of-training evaluation driver."""
from __future__ import annotations

import torch

from core.eval import evaluate, _balanced_pool_for_community
from core.model import build_model
from core.folds import in_dim_from_dataset

from tests.test_data import make_mock_dataset, _custom_config


def test_balanced_pool_construction_member_label_one():
    ds = make_mock_dataset(n_samples=4, n_gut=10, n_clusters=8, k_hard=2)
    cands, labels, pool_tag = _balanced_pool_for_community(ds, 0)
    n_members = ds.samples["communities"][0][0].numel()
    # β semantic: hard-neg pool is union over members' top-K, deduplicated.
    # Cardinality is bounded above by n_members × K and below by 1.
    K = ds.hard_negatives["per_variant"]["10K"]["topk_motu_ids"].shape[1]
    n_hardnegs = labels.numel() - n_members
    assert 1 <= n_hardnegs <= n_members * K
    assert (labels[:n_members] == 1).all()
    assert (labels[n_members:] == 0).all()
    assert (pool_tag[:n_members] == 0).all()    # gut
    assert (pool_tag[n_members:] == 1).all()    # non-gut


def test_evaluate_runs_end_to_end_and_returns_lifts():
    cfg = _custom_config(min_richness_after_rarefaction=3)
    ds = make_mock_dataset(n_samples=20, n_gut=12, n_clusters=15, k_hard=3)
    ds.splits["fold_assignment"] = torch.tensor([0]*4 + [1]*16)

    in_dim = in_dim_from_dataset(ds, cfg.features.default_variant)
    model = build_model(in_dim=in_dim, config=cfg)

    out = evaluate(model, ds, fold=0, config=cfg, ndcg_k=20)

    assert out["fold"] == 0
    assert out["n_communities"] >= 1
    # Five lifts present.
    for name in ("prevalence", "cooccurrence_community_average", "cooccurrence_prevalence_weighted",
                 "cooccurrence_conditional", "cooccurrence_pooled"):
        assert f"lift_over_{name}" in out, f"missing lift_over_{name}"
    # Each lift dict has mean / std / n.
    assert "mean" in out["lift_over_prevalence"]
    # AUROC reported.
    assert "auroc_balanced" in out


def test_evaluate_random_model_lifts_finite():
    """For a randomly-initialised model the lifts may be ≤ 1, but they should
    be finite numbers, not NaN/inf."""
    cfg = _custom_config(min_richness_after_rarefaction=3)
    ds = make_mock_dataset(n_samples=30, n_gut=12, n_clusters=15, k_hard=3)
    ds.splits["fold_assignment"] = torch.tensor([0]*5 + [1]*25)

    in_dim = in_dim_from_dataset(ds, cfg.features.default_variant)
    model = build_model(in_dim=in_dim, config=cfg)

    out = evaluate(model, ds, fold=0, config=cfg, ndcg_k=10)

    for name in ("prevalence", "cooccurrence_community_average", "cooccurrence_prevalence_weighted",
                 "cooccurrence_conditional", "cooccurrence_pooled"):
        m = out[f"lift_over_{name}"]["mean"]
        # Allow NaN only if no community had a non-zero baseline NDCG;
        # otherwise must be finite.
        if out[f"lift_over_{name}"]["n"] > 0:
            assert torch.isfinite(torch.tensor(m)), f"lift {name} = {m} not finite"


def test_baseline_scoring_excludes_candidate_and_matches_naive_leave_one_out():
    """Vectorised self-exclusion must eliminate self-co-occurrence leakage and match
    explicit leave-one-out scoring across all five baselines."""
    from core.baselines import all_baselines
    from core.eval import _score_baseline_self_excluded

    # Training communities: {0, 1}, {2, 3}, {1, 2, 4}, {3, 4, 5}.
    # mOTU 0 never co-occurs with 2 or 3.
    train = [
        (torch.tensor([0, 1]), torch.tensor([0.5, 0.5])),
        (torch.tensor([2, 3]), torch.tensor([0.5, 0.5])),
        (torch.tensor([1, 2, 4]), torch.tensor([0.4, 0.3, 0.3])),
        (torch.tensor([3, 4, 5]), torch.tensor([0.4, 0.3, 0.3])),
    ]
    bls = {name: bl.fit(train, 6) for name, bl in all_baselines().items()}

    # Held-out community {0, 2, 3}: mOTU 0 has zero co-occurrence with {2, 3}.
    comm = torch.tensor([0, 2, 3])
    mixed_cands = torch.tensor([0, 2, 3, 4, 5])
    for name, bl in bls.items():
        got_members = _score_baseline_self_excluded(bl, comm, comm)
        if name != "prevalence":
            assert got_members[0].item() == 0.0, f"{name} leaked self-co-occurrence"
            assert got_members[1].item() > 0.0 and got_members[2].item() > 0.0

        got_mixed = _score_baseline_self_excluded(bl, comm, mixed_cands)
        want_mixed = torch.tensor([
            bl.score_community(comm[comm != int(c)], torch.tensor([int(c)]))[0].item()
            for c in mixed_cands
        ])
        assert torch.allclose(got_mixed, want_mixed, atol=1e-6), (
            f"{name} vectorised != naive: {got_mixed} vs {want_mixed}"
        )

    # Duplicate-only community [0, 0]: self-excluded member 0 scores 0.0 while
    # non-members 1..5 still match naive leave-one-out across all baselines.
    dup_comm = torch.tensor([0, 0])
    for name, bl in bls.items():
        got_dup = _score_baseline_self_excluded(bl, dup_comm, mixed_cands)
        want_dup = torch.tensor([
            bl.score_community(dup_comm[dup_comm != int(c)], torch.tensor([int(c)]))[0].item()
            for c in mixed_cands
        ])
        assert torch.allclose(got_dup, want_dup, atol=1e-6), f"{name} dup mismatch"

    # Single-member community cannot hold out its only member -> all zeros.
    singleton = torch.tensor([0])
    for name, bl in bls.items():
        assert _score_baseline_self_excluded(bl, singleton, singleton).item() == 0.0
