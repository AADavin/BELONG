"""Tests for the model registry (configs/models.yaml + core.adapter.load_model)."""
from __future__ import annotations

import pytest

from core.adapter import AdapterError, list_models, load_adapter, load_model


def test_list_models_has_a_default():
    ms = list_models()
    assert len(ms) >= 1
    assert "belong-gut-p001" in [m["name"] for m in ms]
    assert sum(m["is_default"] for m in ms) == 1
    entry = next(m for m in ms if m["name"] == "belong-gut-p001")
    assert entry["is_default"], "belong-gut-p001 is the default model"
    assert entry["feature_variant"] == "20K"
    assert entry["multifold"] is True


def test_load_model_missing_checkpoint_gives_clear_error():
    """A missing checkpoint must say so AND say how to fix it.

    Uses fold 99 (which never exists) so the test behaves the same whether or not
    real weights happen to be synced on this machine.
    """
    with pytest.raises(AdapterError) as e:
        load_model(fold=99)
    msg = str(e.value)
    assert "checkpoint not found" in msg
    # The error is the documentation a collaborator actually hits — keep it actionable.
    assert "not in git" in msg


def test_load_model_fold_is_substituted_into_the_path():
    with pytest.raises(AdapterError) as e:
        load_model(fold=99)
    assert "fold99" in str(e.value)   # {fold} → 99 in the resolved path


def test_load_model_unknown_name_lists_options():
    with pytest.raises(AdapterError) as e:
        load_model("does-not-exist")
    assert "Registered" in str(e.value)


def test_config_default_variant_matches_registry():
    """The config fallback must match the variant the shipped weights expect.

    `cfg.features.default_variant` is the fallback for training, eval, data
    loading AND `load_adapter(path)` with no explicit variant. If it drifts from
    the registered model's `feature_variant`, that call builds features the
    checkpoint cannot accept.
    """
    from core.config import load_config

    default_entry = next(m for m in list_models() if m["is_default"])
    assert load_config().features.default_variant == default_entry["feature_variant"]


def test_provenance_is_recorded_in_checkpoints():
    """Every checkpoint records which code produced it."""
    from core.train import _provenance

    p = _provenance()
    assert set(p) >= {"git_commit", "git_dirty", "torch", "python", "host"}


def test_checkpoint_carries_its_config_and_reloads(tmp_path):
    """A checkpoint saved with `model_config` rebuilds its exact architecture,
    independent of the current configs/model.yaml."""
    import torch
    from dataclasses import asdict
    from core.config import load_config
    from core.model import build_model

    cfg = load_config()
    model = build_model(64, cfg)
    ckpt = tmp_path / "x_fold0_best.pt"
    torch.save({"variant_id": "x", "fold": 0,
                "model_state": model.state_dict(),
                "model_config": asdict(cfg.model)}, ckpt)

    adapter = load_adapter(str(ckpt))
    assert adapter.in_dim == 64
    assert adapter.family == "mlm"


def test_checkpoint_records_what_it_was_trained_on(tmp_path):
    """A checkpoint must say what DATA it saw, not only how it is shaped.

    Once several datasets differ only by their presence threshold, two
    checkpoints can be identical in architecture and mean different things. If
    this test fails, a training run is producing weights nobody can place.
    """
    from core.adapter import describe_checkpoint
    from core.train import train_masked_lm
    from tests.test_train import _make_train_setup

    cfg, ds, _, _ = _make_train_setup()
    ds.source = {"path": "/toy/ds.pt", "name": "ds.pt", "n_samples": ds.n_samples,
                 "n_gut_motus": ds.n_gut_motus, "identified_by": "size+mtime"}

    train_masked_lm("toy", ds, fold=1, k_neg=3, mining_pool_size=4,
                    mining_chunk_size=2, feature_variant="10K", short_log=True,
                    val_batches=1, config=cfg, checkpoint_dir=tmp_path)

    # *_best.pt specifically. Training also writes *_last.pt, the state a continuation
    # needs, and a bare *.pt glob returns them in arbitrary order -- so this asserted
    # against whichever the filesystem happened to list first.
    ckpts = list(tmp_path.glob("*_best.pt"))
    assert ckpts, "training wrote no best checkpoint"
    info = describe_checkpoint(ckpts[0])

    # the data settings, which are the whole point of this record
    assert info["membership_threshold"] == cfg.data.membership_threshold
    assert info["rarefaction_depth"] == cfg.data.rarefaction_depth
    assert info["n_mask"] == cfg.data.masked_lm_n_mask
    # which dataset produced it
    assert info["dataset_name"] == "ds.pt"
    assert info["dataset_samples"] == ds.n_samples
    # the run's own identity
    assert info["fold"] == 1
    assert info["seed"] == cfg.training.random_seed
    assert info["feature_variant"] == "10K"
    # and it knows it is comparable
    assert info["complete"] is True


def test_describe_checkpoint_tolerates_an_old_checkpoint(tmp_path):
    """Checkpoints written before this record existed must still load, and must
    report that they are not comparable rather than pretending otherwise."""
    import torch
    from dataclasses import asdict
    from core.adapter import describe_checkpoint
    from core.config import load_config
    from core.model import build_model

    cfg = load_config()
    old = tmp_path / "old_fold0_best.pt"
    torch.save({"variant_id": "old", "fold": 0,
                "model_state": build_model(64, cfg).state_dict(),
                "model_config": asdict(cfg.model)}, old)

    info = describe_checkpoint(old)
    assert info["embed_dim"] == cfg.model.embed_dim   # what it does know
    assert info["membership_threshold"] is None       # what it does not
    assert info["complete"] is False


def test_describe_checkpoint_distinguishes_an_ablation_from_a_baseline():
    """A results table that cannot tell the runs apart is worthless."""
    import torch
    from dataclasses import asdict
    from core.adapter import describe_checkpoint
    from core.config import load_config
    import copy, tempfile
    from pathlib import Path

    d = Path(tempfile.mkdtemp())
    rows = []
    for name, ro, sa in (("base", "cross_attention", True), ("abl", "mean", False)):
        cfg = copy.deepcopy(load_config())
        object.__setattr__(cfg.model, "readout", ro)
        object.__setattr__(cfg.model, "use_self_attention", sa)
        p = d / f"{name}.pt"
        torch.save({"variant_id": name, "fold": 0, "model_config": asdict(cfg.model)}, p)
        rows.append(describe_checkpoint(p))
    differing = {k for k in rows[0] if rows[0][k] != rows[1][k]} - {"path", "variant_id"}
    assert {"readout", "use_self_attention"} <= differing, (
        f"the two runs are indistinguishable except by {differing}")


def test_describe_checkpoint_rejects_a_non_checkpoint():
    import torch, tempfile, pytest
    from pathlib import Path
    from core.adapter import describe_checkpoint
    from core.adapter.loader import AdapterError
    p = Path(tempfile.mkdtemp()) / "notacheckpoint.pt"
    torch.save(torch.randn(4), p)
    with pytest.raises(AdapterError):
        describe_checkpoint(p)


def test_describe_checkpoint_records_community_repr_and_val_metrics(tmp_path):
    """Published checkpoints store only mean_random_* metrics while training checkpoints
    carry both mean_* and mean_random_*. Expose val_random_* explicitly without shifting
    val_* on training checkpoints."""
    import torch

    from core.adapter import describe_checkpoint

    release = tmp_path / "release.pt"
    torch.save({
        "variant_id": "belong-gut-p001",
        "fold": 0,
        "model_config": {
            "embed_dim": 16, "n_layers": 1, "attention_heads": 2,
            "community_repr": "mean_bag", "pathway_dim": 12,
        },
        "val_metrics": {
            "mean_random_hit_at_10": 0.9737,
            "mean_random_mrr": 0.7964,
        },
    }, release)
    info = describe_checkpoint(release)
    assert info["community_repr"] == "mean_bag"
    assert info["pathway_dim"] == 12
    assert info["val_hit_at_10"] == pytest.approx(0.9737)
    assert info["val_mrr"] == pytest.approx(0.7964)
    assert info["val_random_hit_at_10"] == pytest.approx(0.9737)
    assert info["val_random_mrr"] == pytest.approx(0.7964)

    both = tmp_path / "both.pt"
    torch.save({
        "variant_id": "train_run",
        "fold": 0,
        "val_metrics": {
            "mean_hit_at_10": 0.867,
            "mean_mrr": 0.625,
            "mean_loss": 1.387,
            "mean_random_hit_at_10": 0.969,
            "mean_random_mrr": 0.780,
            "mean_random_loss": 1.120,
        },
    }, both)
    both_info = describe_checkpoint(both)
    assert both_info["val_hit_at_10"] == pytest.approx(0.867)
    assert both_info["val_random_hit_at_10"] == pytest.approx(0.969)
    assert both_info["val_loss"] == pytest.approx(1.387)
    assert both_info["val_random_loss"] == pytest.approx(1.120)
