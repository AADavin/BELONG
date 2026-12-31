"""Tests for core/model.py — the membership model + factory."""
from __future__ import annotations

import pytest
import torch

from core.model import (
    CommunityContext,
    EmbeddingMLP,
    ClassifierMLP,
    MembershipModel,
    build_model,
)


# ────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────

def make_batch(B=4, K=10, in_dim=11, with_mask=False):
    """Synthetic input matching the data layer's output shape."""
    x_members   = torch.randn(B, K, in_dim)
    x_candidate = torch.randn(B, in_dim)
    x_global    = torch.randn(B, 1)
    mask = None
    if with_mask:
        mask = torch.ones(B, K, dtype=torch.bool)
        mask[0, -2:] = False   # last 2 positions of sample 0 are padding
    return x_members, x_candidate, x_global, mask


def tiny_model(embed_dim=16, n_layers=1, n_heads=2, in_dim=11):
    return MembershipModel(in_dim=in_dim, embed_dim=embed_dim,
                           n_layers=n_layers, n_heads=n_heads)


# A couple of shapes to exercise depth/width without a sweep grid.
CONFIGS = [(16, 1), (16, 2), (32, 1)]


# ────────────────────────────────────────────────────────────────────────
# Building blocks
# ────────────────────────────────────────────────────────────────────────

def test_embedding_mlp_shapes():
    m = EmbeddingMLP(in_dim=11, embed_dim=32)
    out = m(torch.randn(4, 10, 11))
    assert out.shape == (4, 10, 32)


def test_classifier_mlp_shapes():
    cls = ClassifierMLP(embed_dim=32)
    out = cls(torch.randn(4, 32), torch.randn(4, 32), torch.randn(4, 1))
    assert out.shape == (4,)


def test_identity_preservation_per_member_embedding():
    """The shared EmbeddingMLP is applied per-organism — embedding the same
    member gives the same output regardless of position."""
    embed = EmbeddingMLP(in_dim=11, embed_dim=8)
    x = torch.randn(11)
    e1 = embed(x.unsqueeze(0))[0]
    e2 = embed(x.unsqueeze(0).unsqueeze(0))[0, 0]
    assert torch.allclose(e1, e2, atol=1e-6)


# ────────────────────────────────────────────────────────────────────────
# Forward shape, masking, order invariance, backprop
# ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("embed_dim,n_layers", CONFIGS)
def test_forward_shape_is_logit_per_sample(embed_dim, n_layers):
    model = tiny_model(embed_dim, n_layers)
    x_m, x_c, x_g, _ = make_batch(B=4, K=10, in_dim=11)
    out = model(x_m, x_c, x_g)
    assert out.shape == (4,)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("embed_dim,n_layers", CONFIGS)
def test_handles_variable_K_with_mask(embed_dim, n_layers):
    model = tiny_model(embed_dim, n_layers)
    x_m, x_c, x_g, mask = make_batch(B=4, K=10, in_dim=11, with_mask=True)
    out = model(x_m, x_c, x_g, member_mask=mask)
    assert out.shape == (4,)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("embed_dim,n_layers", CONFIGS)
def test_order_invariance_under_permutation(embed_dim, n_layers):
    """Shuffling members must not change the output (deterministic model)."""
    torch.manual_seed(0)
    model = tiny_model(embed_dim, n_layers).eval()
    x_m, x_c, x_g, _ = make_batch(B=2, K=8, in_dim=11)
    perm = torch.randperm(x_m.shape[1])
    with torch.no_grad():
        out1 = model(x_m, x_c, x_g)
        out2 = model(x_m[:, perm, :], x_c, x_g)
    assert torch.allclose(out1, out2, atol=1e-5)


def test_per_species_processing_no_premature_aggregation():
    """The first operation on the community is a per-member MLP, not a
    sum/mean over K — verify K is preserved through the embedding."""
    model = tiny_model()
    x_m, _, _, _ = make_batch(B=2, K=7, in_dim=11)
    assert model.embed(x_m).shape == (2, 7, 16)


@pytest.mark.parametrize("embed_dim,n_layers", CONFIGS)
def test_gradient_flows_through_model(embed_dim, n_layers):
    model = tiny_model(embed_dim, n_layers)
    x_m, x_c, x_g, _ = make_batch(B=2, K=5, in_dim=11)
    x_m.requires_grad_(True)
    x_c.requires_grad_(True)
    model(x_m, x_c, x_g).sum().backward()
    assert x_m.grad is not None and torch.isfinite(x_m.grad).all()
    assert x_c.grad is not None and torch.isfinite(x_c.grad).all()


# ────────────────────────────────────────────────────────────────────────
# Factory
# ────────────────────────────────────────────────────────────────────────

def test_build_model_from_config_runs_forward():
    """build_model(in_dim) builds the MembershipModel from configs/model.yaml."""
    model = build_model(in_dim=11)
    assert isinstance(model, MembershipModel)
    x_m, x_c, x_g, _ = make_batch(B=2, K=5, in_dim=11)
    out = model(x_m, x_c, x_g)
    assert out.shape == (2,)
    assert torch.isfinite(out).all()


# ────────────────────────────────────────────────────────────────────────
# Encode/score split + batched-candidate path
# ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("embed_dim,n_layers", CONFIGS)
def test_encode_score_split_matches_forward(embed_dim, n_layers):
    """forward(x_m, x_c, x_g) == score_candidate(encode_community(x_m, x_g), x_c)."""
    torch.manual_seed(0)
    model = tiny_model(embed_dim, n_layers).eval()
    x_m, x_c, x_g, mask = make_batch(B=4, K=10, in_dim=11, with_mask=True)
    out_forward = model(x_m, x_c, x_g, member_mask=mask)
    ctx = model.encode_community(x_m, x_g, member_mask=mask)
    out_split = model.score_candidate(ctx, x_c)
    assert out_forward.shape == out_split.shape == (4,)
    assert torch.equal(out_forward, out_split)


@pytest.mark.parametrize("embed_dim,n_layers", CONFIGS)
def test_score_candidate_batched_matches_per_candidate(embed_dim, n_layers):
    """Scoring [B, n_cand, in_dim] in one call matches scoring each slice."""
    torch.manual_seed(0)
    model = tiny_model(embed_dim, n_layers).eval()
    B, K, n_cand = 3, 8, 5
    x_m = torch.randn(B, K, 11)
    x_g = torch.randn(B, 1)
    x_cand_batch = torch.randn(B, n_cand, 11)
    ctx = model.encode_community(x_m, x_g)
    scores_batched = model.score_candidate(ctx, x_cand_batch)
    assert scores_batched.shape == (B, n_cand)
    for i in range(n_cand):
        scores_single = model.score_candidate(ctx, x_cand_batch[:, i])
        assert torch.allclose(scores_batched[:, i], scores_single, atol=1e-6)


def test_score_candidate_gradient_flows_to_community_encoder():
    """Gradient through score_candidate(encode_community(...), x_c) must reach
    the community-encoder params — the property masked-LM training depends on."""
    torch.manual_seed(0)
    model = tiny_model(embed_dim=16, n_layers=2).train()
    x_m = torch.randn(2, 6, 11)
    x_g = torch.randn(2, 1)
    x_cand_batch = torch.randn(2, 4, 11)
    ctx = model.encode_community(x_m, x_g)
    model.score_candidate(ctx, x_cand_batch).sum().backward()
    embed_grad = sum(p.grad.abs().sum().item()
                     for p in model.embed.parameters() if p.grad is not None)
    clf_grad = sum(p.grad.abs().sum().item()
                   for p in model.classifier.parameters() if p.grad is not None)
    assert embed_grad > 0, "embedding MLP got no gradient"
    assert clf_grad > 0, "classifier got no gradient"


def test_community_context_is_a_named_tuple():
    model = build_model(in_dim=11)
    x_m, _, x_g, _ = make_batch(B=2, K=5, in_dim=11)
    ctx = model.encode_community(x_m, x_g)
    assert isinstance(ctx, CommunityContext)
    assert ctx.keys.shape[0] == 2 and ctx.keys.shape[1] == 5
    assert ctx.x_global.shape == (2, 1)


def test_score_candidate_n_cand_equals_one_returns_2d():
    """x_candidate [B, 1, in_dim] returns [B, 1], NOT collapsed to [B]."""
    torch.manual_seed(0)
    model = tiny_model().eval()
    x_m, x_c_single, x_g, _ = make_batch(B=3, K=5, in_dim=11)
    ctx = model.encode_community(x_m, x_g)
    out_single = model.score_candidate(ctx, x_c_single)              # [B]
    out_batched = model.score_candidate(ctx, x_c_single.unsqueeze(1))  # [B, 1]
    assert out_single.shape == (3,)
    assert out_batched.shape == (3, 1)
    assert torch.allclose(out_single, out_batched.squeeze(1), atol=1e-6)


# ── Ablation switches (2026-08-20) ──────────────────────────────────────────
# The switches must be invisible when off. If any of these fail, adding them
# changed the plain model, and every baseline run is wasted.

def _cfg(**over):
    """A config with some switches overridden.

    Deep-copies, because ``load_config`` is cached and returns a shared object:
    mutating it in place leaks the override into every later caller, including
    other tests. That is exactly how the first version of this helper failed.
    """
    import copy
    from core.config import load_config
    c = copy.deepcopy(load_config())
    for k, v in over.items():
        object.__setattr__(c.model, k, v)
    return c


# The numbers the default model produced on 2026-08-20, before any ablation switch
# was wired. They are the only thing in this suite that pins the DEFAULT model's
# maths. Do not "update" them to make a test pass: if they move, the plain model
# changed, and every baseline run is invalid.
_GOLDEN_PARAMS = 742_657
_GOLDEN_SCORES = [-0.632442, -0.758119, -0.787630, -1.004267, -0.992057, -0.984124]


def test_the_default_model_still_produces_the_same_numbers():
    """Pin the default model against recorded values, not against itself.

    The first version of this test compared the new code to the new code at its
    defaults, which is a tautology: a reviewer changed the residual in the
    cross-attention read-out and all 150 tests still passed.
    """
    import torch
    from core.model import build_model
    torch.manual_seed(0)
    m = build_model(64, _cfg()).eval()
    assert sum(p.numel() for p in m.parameters()) == _GOLDEN_PARAMS
    xm = torch.arange(2 * 6 * 64, dtype=torch.float32).reshape(2, 6, 64) / 1000.0
    xg = torch.zeros(2, 1)
    xc = torch.arange(2 * 3 * 64, dtype=torch.float32).reshape(2, 3, 64) / 1000.0
    with torch.no_grad():
        got = m.score_candidate(m.encode_community(xm, xg), xc).flatten().tolist()
    for g, w in zip(got, _GOLDEN_SCORES):
        assert abs(g - w) < 1e-5, f"the DEFAULT model changed: {got} != {_GOLDEN_SCORES}"


def test_every_model_field_is_read_from_yaml():
    """Config.from_dict lists ModelConfig's fields one by one, so a new field is
    silently dropped unless it is added there too. That shipped once: the ablation
    switches were unreachable through configs/model.yaml and an ablation run would
    have trained the baseline."""
    import dataclasses, inspect, re
    from core.config import Config, ModelConfig
    src = inspect.getsource(Config.from_dict)
    missing = [f.name for f in dataclasses.fields(ModelConfig)
               if not re.search(r"\b" + f.name + r"\s*=", src)]
    assert not missing, f"ModelConfig fields never read from YAML: {missing}"


def test_switches_are_reachable_through_a_real_yaml_file():
    """End to end through load_config, not through the dataclass. This is the path
    a real run uses, and it is the one that was broken."""
    import tempfile
    from pathlib import Path
    from core.config import load_config
    from core.model import build_model
    base = Path("configs/model.yaml").read_text()
    p = Path(tempfile.mkdtemp()) / "ablate.yaml"
    p.write_text(base.replace('readout:                     "cross_attention"',
                              'readout:                     "mean"')
                     .replace("use_self_attention:          true",
                              "use_self_attention:          false"))
    cfg = load_config(str(p))
    assert cfg.model.readout == "mean" and cfg.model.use_self_attention is False
    n = sum(x.numel() for x in build_model(64, cfg).parameters())
    assert n < _GOLDEN_PARAMS, "the YAML asked for an ablation and got the default model"


def test_declared_but_unimplemented_switches_refuse_to_run(monkeypatch):
    """A switch that is recorded in the checkpoint but does nothing would give us a
    checkpoint documenting an architecture it does not have.

    Every declared switch IS implemented now, so `_NOT_YET_IMPLEMENTED` is empty and
    there is nothing real to reject. The mechanism still has to work for the next one,
    so the test declares a fake entry and checks the refusal fires. Deleting this test
    when the list emptied would have quietly removed the guard.
    """
    import pytest
    from core.config import ModelConfig
    monkeypatch.setattr(ModelConfig, "_NOT_YET_IMPLEMENTED", {"readout": "cross_attention"})
    with pytest.raises(NotImplementedError):
        ModelConfig(embed_dim=32, n_layers=1, attention_heads=4, dropout=0.0, readout="mean")


def test_the_unimplemented_list_is_empty_and_that_is_deliberate():
    """If someone adds a switch to ModelConfig and forgets to wire it, they must also
    add it here. An empty list is a claim: every declared switch does something."""
    from core.config import ModelConfig
    assert ModelConfig._NOT_YET_IMPLEMENTED == {}, (
        f"{sorted(ModelConfig._NOT_YET_IMPLEMENTED)} are declared but not implemented; "
        f"wire them up or the checkpoints they write will lie")


def test_each_switch_actually_removes_its_parameters():
    """A switch that changes nothing is a switch that is not wired up."""
    from core.model import build_model
    n = lambda c: sum(p.numel() for p in build_model(64, c).parameters())
    full = n(_cfg())
    assert n(_cfg(use_self_attention=False)) < full, "self-attention switch is inert"
    assert n(_cfg(readout="mean")) < full, "readout switch is inert"
    assert n(_cfg(readout="max")) < full
    assert n(_cfg(use_self_attention=False, readout="mean")) < n(_cfg(readout="mean"))


def test_every_switch_combination_runs_and_shapes_hold():
    import torch
    from core.model import build_model
    for ro in ("cross_attention", "mean", "max"):
        for sa in (True, False):
            m = build_model(64, _cfg(readout=ro, use_self_attention=sa)).eval()
            xm, xg = torch.randn(2, 7, 64), torch.zeros(2, 1)
            mask = torch.ones(2, 7, dtype=torch.bool); mask[1, 5:] = False   # padding
            ctx = m.encode_community(xm, xg, member_mask=mask)
            with torch.no_grad():
                assert m.score_candidate(ctx, torch.randn(2, 4, 64)).shape == (2, 4)
                assert m.score_candidate(ctx, torch.randn(2, 64)).shape == (2,)


def test_pooled_readouts_ignore_padding():
    """A mean over padded slots would dilute the community; a max would read -inf."""
    import torch
    from core.model import build_model
    for ro in ("mean", "max"):
        m = build_model(64, _cfg(readout=ro)).eval()
        xg, xc = torch.zeros(1, 1), torch.randn(1, 64)
        real = torch.randn(1, 4, 64)
        padded = torch.cat([real, torch.randn(1, 3, 64)], dim=1)      # 3 junk members
        mask = torch.tensor([[True] * 4 + [False] * 3])
        with torch.no_grad():
            a = m.score_candidate(m.encode_community(real, xg), xc)
            b = m.score_candidate(m.encode_community(padded, xg, member_mask=mask), xc)
        assert torch.allclose(a, b, atol=1e-5), f"{ro} readout is reading padding"


def test_old_checkpoints_rebuild_with_the_original_behaviour():
    """A checkpoint saved before the switches existed must default to them off."""
    from core.model import build_model_from_arch
    m = build_model_from_arch(64, {"embed_dim": 32, "n_layers": 1, "attention_heads": 4})
    assert m.use_self_attention is True
    assert m.readout == "cross_attention"
    assert len(m.sa_layers) == 1 and len(m.ca_layers) == 1


def test_an_unknown_readout_is_rejected_not_silently_treated_as_max():
    """build_model_from_arch reads a raw dict off a checkpoint, so a typo must not
    fall through to max pooling."""
    import pytest
    from core.model import MembershipModel, build_model_from_arch
    with pytest.raises(ValueError):
        MembershipModel(64, 32, n_layers=1, n_heads=4, readout="crossattention")
    with pytest.raises(ValueError):
        build_model_from_arch(64, {"embed_dim": 32, "n_layers": 1,
                                   "attention_heads": 4, "readout": "banana"})


def test_max_readout_survives_a_fully_masked_community():
    """One NaN row would poison the gradients of every parameter through the shared
    head, not just its own row."""
    import torch
    from core.model import build_model
    m = build_model(64, _cfg(readout="max", use_self_attention=False))
    xm, xg = torch.randn(2, 5, 64), torch.zeros(2, 1)
    mask = torch.ones(2, 5, dtype=torch.bool); mask[1] = False       # row 1 empty
    s = m.score_candidate(m.encode_community(xm, xg, member_mask=mask),
                          torch.randn(2, 64))
    assert torch.isfinite(s).all(), f"non-finite score: {s}"
    s.sum().backward()
    bad = [n for n, p in m.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"NaN gradients leaked into: {bad[:5]}"


def test_pooled_readouts_follow_the_model_dtype():
    """Hard-coding float32 in the pooling breaks half precision."""
    import torch
    from core.model import build_model
    for ro in ("mean", "max"):
        m = build_model(64, _cfg(readout=ro)).eval().to(torch.bfloat16)
        xm, xg = (torch.randn(1, 4, 64).bfloat16(), torch.zeros(1, 1).bfloat16())
        with torch.no_grad():
            s = m.score_candidate(m.encode_community(xm, xg), torch.randn(1, 64).bfloat16())
        assert s.dtype == torch.bfloat16


def test_no_nan_gradients_from_a_fully_masked_community():
    """The NaN is born in attention, not in the readout.

    An all-True key_padding_mask row makes MultiheadAttention softmax over all -inf,
    and that NaN reaches the gradients of EVERY parameter through the shared head.
    A first fix guarded only the max readout: it cleaned the forward pass for one of
    three readouts and left 11 parameters still receiving NaN gradients. This checks
    all six combinations, gradients included.
    """
    import torch
    from core.model import MembershipModel
    for readout in ("cross_attention", "mean", "max"):
        for use_sa in (True, False):
            torch.manual_seed(0)
            m = MembershipModel(8, 16, n_layers=1, n_heads=2,
                                readout=readout, use_self_attention=use_sa)
            mask = torch.ones(3, 5, dtype=torch.bool)
            mask[1] = False                                   # row 1: no members at all
            out = m(torch.randn(3, 5, 8), torch.randn(3, 8), torch.zeros(3, 1),
                    member_mask=mask)
            assert torch.isfinite(out).all(), f"{readout}/sa={use_sa}: non-finite score"
            out.sum().backward()
            bad = [n for n, p in m.named_parameters()
                   if p.grad is not None and not torch.isfinite(p.grad).all()]
            assert not bad, f"{readout}/sa={use_sa}: NaN gradients in {len(bad)} tensors"


def test_a_misspelled_config_key_is_rejected():
    """Silently dropping an unknown key has the same outcome as never reading it:
    you ask for an ablation and train the baseline."""
    import tempfile, pytest
    from pathlib import Path
    from core.config import load_config
    base = Path("configs/model.yaml").read_text()
    p = Path(tempfile.mkdtemp()) / "typo.yaml"
    p.write_text(base.replace("use_self_attention:", "use_selfattention:"))
    with pytest.raises(ValueError, match="unknown key"):
        load_config(str(p))


def test_arch_dict_cannot_smuggle_in_an_unimplemented_switch(monkeypatch):
    """A checkpoint claiming a switch we never built must not rebuild as the default
    model: the weights would not match the architecture it advertises. Same fake entry
    as above, because the real list is empty now."""
    import pytest
    from core.config import ModelConfig
    from core.model import build_model_from_arch
    monkeypatch.setattr(ModelConfig, "_NOT_YET_IMPLEMENTED", {"readout": "cross_attention"})
    with pytest.raises(NotImplementedError):
        build_model_from_arch(64, {"embed_dim": 16, "n_layers": 1,
                                   "attention_heads": 2, "readout": "mean"})


# ── the abundance switch ────────────────────────────────────────────────────
def test_abundance_off_makes_the_model_ignore_the_abundance_column():
    """The load-bearing one. Callers still pass genes + abundance exactly as the
    dataset stores them, so 'off' has to mean the model cannot see that column, not
    that someone remembered to stop sending it. Two inputs differing ONLY in abundance
    must score identically."""
    import torch
    from core.model import build_model
    torch.manual_seed(0)
    m = build_model(20, _tiny_cfg(use_abundance=False)).eval()
    xm = torch.bernoulli(torch.full((1, 4, 20), 0.4)); xm[..., -1] = -7.0
    xc = torch.bernoulli(torch.full((1, 20), 0.4)); xc[..., -1] = -7.0
    mask = torch.ones(1, 4, dtype=torch.bool)
    xm2, xc2 = xm.clone(), xc.clone()
    xm2[..., -1] = 3.5                                  # wildly different abundances
    xc2[..., -1] = -0.1
    with torch.no_grad():
        a = m(xm, xc, torch.zeros(1, 1), mask)
        b = m(xm2, xc2, torch.zeros(1, 1), mask)
    assert torch.allclose(a, b, atol=1e-7), f"abundance still reaches the model: {a} vs {b}"


def test_abundance_on_does_use_the_column():
    """The other half: if the default ignored abundance too, the test above would pass
    for the wrong reason."""
    import torch
    from core.model import build_model
    torch.manual_seed(0)
    m = build_model(20, _tiny_cfg()).eval()
    xm = torch.bernoulli(torch.full((1, 4, 20), 0.4)); xm[..., -1] = -7.0
    xc = torch.bernoulli(torch.full((1, 20), 0.4)); xc[..., -1] = -7.0
    mask = torch.ones(1, 4, dtype=torch.bool)
    xm2 = xm.clone(); xm2[..., -1] = 3.5
    with torch.no_grad():
        a = m(xm, xc, torch.zeros(1, 1), mask)
        b = m(xm2, xc, torch.zeros(1, 1), mask)
    assert not torch.allclose(a, b, atol=1e-6), "the default model ignores abundance"


def test_abundance_off_shrinks_the_input_layer():
    from core.model import build_model
    on = build_model(20, _tiny_cfg()).embed.mlp[0]
    off = build_model(20, _tiny_cfg(use_abundance=False)).embed.mlp[0]
    assert off.in_features == on.in_features - 1 == 19


def test_sparse_encoder_still_matches_dense_with_abundance_off():
    """The sparse path treats the last column specially because it is the one
    non-binary input. With abundance off every column is binary and that branch must
    not run, or one column of every organism is handled twice."""
    import copy
    import torch
    from core.model import build_model
    torch.manual_seed(0)
    dense = build_model(20, _tiny_cfg(use_abundance=False)).eval()
    sparse = copy.deepcopy(dense)
    sparse.embed.gene_encoder = "sparse"
    x = torch.bernoulli(torch.full((3, 20), 0.4))
    with torch.no_grad():
        assert torch.allclose(dense.embed(x[..., :-1]), sparse.embed(x[..., :-1]), atol=1e-5)


def test_pathway_flat_bucket_has_no_abundance_column_when_abundance_is_off():
    from core.model import MembershipModel
    off = MembershipModel(10, 8, n_layers=1, n_heads=2, gene_encoder="pathway",
                          pathway_groups=[[0, 1, 2], [3, 4]], pathway_dim=3,
                          use_abundance=False)
    assert off.embed._pw_flat_cols.tolist() == [5, 6, 7, 8]   # 9 (abundance) is gone


# ── the complementarity channel ──# ── the complementarity channel ─────────────────────────────────────────────
def _tiny_cfg(**kw):
    """A small config for the switch tests. NOT `_cfg`: that name is already taken by
    the helper the golden test uses, and redefining it here silently pointed the golden
    test at a 16-dimensional model, which it then reported as the default changing."""
    from dataclasses import replace

    from core.config import load_config
    c = load_config()
    return replace(c, model=replace(c.model, embed_dim=16, n_layers=1,
                                    attention_heads=2, dropout=0.0, **kw))


def test_complementarity_reads_the_community_in_gene_space():
    """The point of the channel: the SAME candidate against communities that differ
    only in gene content must score differently, and the difference must survive when
    the two communities are identical in every other respect.

    Without it the community reaches the candidate only through d=16 pooled dimensions,
    so this is also the test that the channel is actually wired to the classifier.
    """
    import torch
    from core.model import build_model
    torch.manual_seed(0)
    G = 12
    model = build_model(G + 1, _tiny_cfg(use_complementarity=True)).eval()
    cand = torch.zeros(1, G + 1)
    cand[0, :4] = 1.0                                   # the candidate carries genes 0-3
    # community A already has those genes; community B has disjoint ones
    a = torch.zeros(1, 2, G + 1); a[0, :, :4] = 1.0
    b = torch.zeros(1, 2, G + 1); b[0, :, 4:8] = 1.0
    mask = torch.ones(1, 2, dtype=torch.bool)
    with torch.no_grad():
        sa = model(a, cand, torch.zeros(1, 1), mask)
        sb = model(b, cand, torch.zeros(1, 1), mask)
    assert not torch.allclose(sa, sb, atol=1e-6), (
        "the candidate scores the same against a community that has its genes and one "
        "that does not, so the complementarity channel is not reaching the classifier")


def test_complementarity_coverage_ignores_padding():
    """Coverage is a fraction of the REAL members. Counting padded slots would make a
    small community's coverage look diluted, and dilution is the signal here."""
    import torch
    from core.model import build_model
    torch.manual_seed(0)
    G = 8
    model = build_model(G + 1, _tiny_cfg(use_complementarity=True)).eval()
    x = torch.zeros(1, 3, G + 1); x[0, :2, :3] = 1.0    # two real members, one pad
    mask = torch.tensor([[True, True, False]])
    with torch.no_grad():
        cov = model.encode_community(x, torch.zeros(1, 1), mask).coverage
    assert torch.allclose(cov[0, :3], torch.ones(3)), "padding diluted the coverage"
    assert torch.allclose(cov[0, 3:], torch.zeros(G - 3))


def test_complementarity_batched_candidates_match_one_at_a_time():
    """score_all takes the batched path and single scoring takes another. They must
    agree, or every ranking in the paper comes from a different function than the
    training loop optimised."""
    import torch
    from core.model import build_model
    torch.manual_seed(0)
    G = 10
    model = build_model(G + 1, _tiny_cfg(use_complementarity=True)).eval()
    members = torch.bernoulli(torch.full((1, 4, G + 1), 0.5))
    mask = torch.ones(1, 4, dtype=torch.bool)
    cands = torch.bernoulli(torch.full((1, 5, G + 1), 0.5))
    with torch.no_grad():
        ctx = model.encode_community(members, torch.zeros(1, 1), mask)
        many = model.score_candidate(ctx, cands)
        one = torch.stack([model.score_candidate(ctx, cands[:, i]) for i in range(5)], 1)
    assert torch.allclose(many, one, atol=1e-5), (many, one)


# ── the pathway-grouped encoder ──────────────────────────────────────────────
def test_pathway_encoder_keeps_an_edit_inside_its_own_group():
    """The reason for grouping. Change a gene in pathway 0 and the first layer's
    pathway-0 slice must move while every other pathway's slice stays put. A flat
    projection moves all 256 outputs, which is why one gene edit vanishes in it."""
    import torch
    from core.model import MembershipModel
    torch.manual_seed(0)
    groups = [[0, 1, 2], [3, 4], [5, 6, 7]]
    m = MembershipModel(10, 8, n_layers=1, n_heads=2, gene_encoder="pathway",
                        pathway_groups=groups, pathway_dim=3).eval()
    x = torch.zeros(1, 10)
    with torch.no_grad():
        before = m.embed._pathway_first_layer(x)
        x[0, 1] = 1.0                                   # a gene in group 0 only
        after = m.embed._pathway_first_layer(x)
    moved = (before - after).abs() > 1e-8
    assert moved[0, :3].any(), "the edited pathway's slice did not move"
    assert not moved[0, 3:9].any(), "the edit leaked into another pathway's slice"


def test_pathway_encoder_puts_unannotated_genes_in_the_flat_bucket():
    """Genes with no pathway must keep the existing flat projection, so the untouched
    43% behaves exactly as it does today, and the abundance column goes with them."""
    import torch
    from core.model import MembershipModel
    m = MembershipModel(10, 8, n_layers=1, n_heads=2, gene_encoder="pathway",
                        pathway_groups=[[0, 1, 2], [3, 4]], pathway_dim=3)
    assert m.embed._pw_flat_cols.tolist() == [5, 6, 7, 8, 9]   # 5-8 unannotated, 9 = abundance


def test_pathway_encoder_refuses_to_build_without_groups():
    """Silently falling back to the flat projection would train the default model and
    record 'pathway' in the checkpoint."""
    import pytest
    from core.model import MembershipModel
    with pytest.raises(ValueError, match="needs pathway_groups"):
        MembershipModel(10, 8, n_layers=1, n_heads=2, gene_encoder="pathway")


def test_a_pathway_checkpoint_carries_its_own_groups():
    """The groups come from the dataset, not the config, so asdict(cfg.model) does not
    contain them. A checkpoint without them cannot rebuild its first layer, and one
    rebuilt from a changed KEGG release would misalign every saved weight."""
    import pytest
    import torch
    from core.model import MembershipModel, build_model_from_arch
    groups = [[0, 1, 2], [3, 4]]
    m = MembershipModel(10, 8, n_layers=1, n_heads=2, gene_encoder="pathway",
                        pathway_groups=groups, pathway_dim=3)
    extras = m.arch_extras()
    assert extras["pathway_groups"] == groups and extras["pathway_dim"] == 3
    arch = {"embed_dim": 8, "n_layers": 1, "attention_heads": 2,
            "gene_encoder": "pathway", **extras}
    rebuilt = build_model_from_arch(10, arch)
    rebuilt.load_state_dict(m.state_dict())            # the real test: shapes line up
    with pytest.raises(ValueError, match="no pathway_groups"):
        build_model_from_arch(10, {"embed_dim": 8, "n_layers": 1, "attention_heads": 2,
                                   "gene_encoder": "pathway"})


def test_sparse_gene_encoder_matches_dense_exactly():
    """The sparse encoder is an optimisation, so any difference is a bug, never a
    result. Checked on the forward pass AND on gradients: a forward-only match would
    hide a wrong backward."""
    import copy
    import torch
    from core.model import build_model

    torch.manual_seed(0); dense = build_model(11064, _cfg())
    torch.manual_seed(0); sparse = build_model(11064, _cfg(gene_encoder="sparse"))
    sparse.load_state_dict(dense.state_dict())

    xm = torch.cat([(torch.rand(2, 5, 11063) > 0.92).float(), torch.randn(2, 5, 1)], -1)
    xc = torch.cat([(torch.rand(2, 3, 11063) > 0.92).float(), torch.randn(2, 3, 1)], -1)
    xg = torch.zeros(2, 1)

    dense.eval(); sparse.eval()
    with torch.no_grad():
        a = dense.score_candidate(dense.encode_community(xm, xg), xc)
        b = sparse.score_candidate(sparse.encode_community(xm, xg), xc)
    assert torch.allclose(a, b, atol=1e-5), f"forward differs by {(a - b).abs().max():.2e}"

    dense.train(); sparse.train()
    torch.manual_seed(1)
    dense.score_candidate(dense.encode_community(xm, xg), xc).sum().backward()
    torch.manual_seed(1)
    sparse.score_candidate(sparse.encode_community(xm, xg), xc).sum().backward()
    gd, gs = dict(dense.named_parameters()), dict(sparse.named_parameters())
    worst = max((gd[k].grad - gs[k].grad).abs().max().item()
                for k in gd if gd[k].grad is not None)
    assert worst < 1e-4, f"gradients differ by {worst:.2e}"


def test_sparse_encoder_refuses_a_stack_it_was_not_written_for():
    import pytest
    from core.model import EmbeddingMLP
    with pytest.raises(NotImplementedError):
        EmbeddingMLP(64, 16, hidden_dims=(32, 32), gene_encoder="sparse")


# ── the candidate-embedding cache ────────────────────────────────────────────

def test_a_precomputed_candidate_embedding_changes_no_score():
    """The adapter reuses embed(catalogue) across communities, because the candidate
    embedding does not depend on the community -- 35% of a scored placement, measured.
    An arithmetic saving must be exactly that: identical values, not close ones. If this
    drifts, every placement and every R1 number computed with the cache is wrong in a
    way nothing else would show."""
    import torch

    from core.config import load_config
    from core.model import build_model

    torch.manual_seed(0)
    cfg = load_config()
    G = 48
    m = build_model(G + 1, cfg).eval()
    xm = torch.bernoulli(torch.full((1, 6, G + 1), 0.4))
    xm[..., -1] = -6.0
    xc = torch.bernoulli(torch.full((1, 20, G + 1), 0.4))
    xc[..., -1] = -6.0
    with torch.no_grad():
        ctx = m.encode_community(xm, torch.zeros(1, 1),
                                 member_mask=torch.ones(1, 6, dtype=torch.bool))
        plain = m.score_candidate(ctx, xc)
        pre = m.score_candidate(ctx, xc, e_candidate=m.embed(m._organism_input(xc)))
    assert torch.equal(plain, pre), (
        f"precomputing the embedding changed the scores by "
        f"{(plain - pre).abs().max().item():.3e}; it must change nothing")


def test_the_cache_is_skipped_when_the_candidate_side_is_community_dependent():
    """With complementarity the candidate's genes are mixed with the COMMUNITY's
    coverage, so nothing on the candidate side is community-independent. Caching an
    embedding there would silently score every community against the first one's
    coverage."""
    import dataclasses

    import torch

    from core.adapter.mlm_adapter import MaskedLMAdapter
    from core.config import load_config
    from core.model import build_model

    cfg = load_config()
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model,
                                                             use_complementarity=True))
    m = build_model(48 + 1, cfg).eval()
    assert m.use_complementarity
    probe = MaskedLMAdapter.__new__(MaskedLMAdapter)
    probe.model = m
    probe._cat_cache_emb = None
    assert probe._catalogue_embedding(torch.zeros(4, 49)) is None, \
        "a complementarity model was offered a cached candidate embedding"


# ── the bag-of-genes null ────────────────────────────────────────────────────

def _bag_cfg(repr_="mean_bag"):
    import dataclasses
    from core.config import load_config
    b = load_config()
    return dataclasses.replace(b, model=dataclasses.replace(b.model, community_repr=repr_))


def test_mean_bag_collapses_to_the_masked_mean_of_the_inputs():
    """The control asks whether a community is more than its average gene content, so
    the average is taken over INPUTS. Averaging embeddings instead would still give each
    member its own encoder pass — most of what a set model buys — and the control would
    test something weaker than it claims."""
    import torch
    from core.model import build_model
    m = build_model(9, _bag_cfg())
    x = torch.randn(2, 5, 9)
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[1, 3:] = False                                  # community 1 has 3 real members
    bag, keep = m._collapse_to_bag(x, mask)
    assert bag.shape == (2, 1, 9)
    assert torch.allclose(bag[0, 0], x[0].mean(0), atol=1e-6)
    assert torch.allclose(bag[1, 0], x[1, :3].mean(0), atol=1e-6), (
        "padding was averaged in: a short community in a wide batch would shrink toward "
        "zero by a factor that depends on the rest of the batch")
    assert keep.shape == (2, 1) and bool(keep.all())


def test_mean_bag_cannot_tell_two_communities_with_the_same_mean_apart():
    """That is the whole point of the null. If it scored them differently it would be
    reading something other than the average, and a tie against the real model would no
    longer mean 'the set buys nothing'."""
    import torch
    from core.model import build_model
    m = build_model(6, _bag_cfg()).eval()
    a = torch.tensor([[[1.0] * 6, [3.0] * 6]])           # mean 2
    b = torch.tensor([[[0.0] * 6, [4.0] * 6]])           # mean 2, different members
    cand, g = torch.randn(1, 6), torch.randn(1, 1)
    mask = torch.ones(1, 2, dtype=torch.bool)
    with torch.no_grad():
        sa = m(a, cand, g, member_mask=mask)
        sb = m(b, cand, g, member_mask=mask)
    assert torch.allclose(sa, sb, atol=1e-6), "mean_bag read more than the mean"


def test_the_set_model_can_tell_them_apart():
    """The companion check. Without it the test above passes for a broken model that
    returns a constant, and the comparison the experiment rests on would be vacuous."""
    import torch
    from core.model import build_model
    torch.manual_seed(0)
    m = build_model(6, _bag_cfg("set")).eval()
    a = torch.tensor([[[1.0] * 6, [3.0] * 6]])
    b = torch.tensor([[[0.0] * 6, [4.0] * 6]])
    cand, g = torch.randn(1, 6), torch.randn(1, 1)
    mask = torch.ones(1, 2, dtype=torch.bool)
    with torch.no_grad():
        sa = m(a, cand, g, member_mask=mask)
        sb = m(b, cand, g, member_mask=mask)
    assert not torch.allclose(sa, sb, atol=1e-6)


def test_community_repr_survives_a_checkpoint_round_trip():
    """A checkpoint must rebuild its own architecture regardless of configs/model.yaml,
    or a bag-of-genes run reloads as the paper's model and its numbers are attributed to
    the wrong thing."""
    from dataclasses import asdict
    from core.model import build_model, build_model_from_arch
    cfg = _bag_cfg()
    m = build_model(9, cfg)
    arch = {**asdict(cfg.model), **m.arch_extras()}
    assert build_model_from_arch(9, arch).community_repr == "mean_bag"
    # and the default is the paper's model, so an old checkpoint is unaffected
    arch.pop("community_repr")
    assert build_model_from_arch(9, arch).community_repr == "set"


def test_an_unknown_community_repr_is_refused():
    import pytest
    from core.model import build_model
    with pytest.raises(ValueError, match="community_repr"):
        build_model(9, _bag_cfg("bag_of_words"))


def test_mean_bag_and_sparse_encoder_combination_is_rejected():
    """mean_bag averages binary genes into continuous fractions, while sparse assumes
    strictly binary inputs via nonzero() and would silently compute a union instead."""
    import pytest

    from core.config import ModelConfig
    from core.model import MembershipModel

    with pytest.raises(ValueError, match="mean_bag"):
        ModelConfig(
            embed_dim=16, n_layers=1, attention_heads=2, dropout=0.0,
            community_repr="mean_bag", gene_encoder="sparse",
        )
    with pytest.raises(ValueError, match="mean_bag"):
        MembershipModel(
            17, 16, n_layers=1, n_heads=2,
            community_repr="mean_bag", gene_encoder="sparse",
        )


def test_sparse_encoder_handles_empty_batch():
    import pytest
    import torch

    from core.model import MembershipModel

    for use_ab in (True, False):
        dense = MembershipModel(
            17, 16, n_layers=1, n_heads=2,
            gene_encoder="dense", use_abundance=use_ab,
        )
        sparse = MembershipModel(
            17, 16, n_layers=1, n_heads=2,
            gene_encoder="sparse", use_abundance=use_ab,
        )
        sparse.load_state_dict(dense.state_dict())
        width = 17 if use_ab else 16
        xd = torch.empty(0, width, requires_grad=True)
        xs = torch.empty(0, width, requires_grad=True)
        out_d = dense.embed(xd)
        out_s = sparse.embed(xs)
        assert out_s.shape == out_d.shape == (0, 16)
        out_d.sum().backward()
        out_s.sum().backward()
        assert xs.grad is not None and torch.equal(xs.grad, xd.grad)
        assert sparse.embed.mlp[0].weight.grad is not None
        assert sparse.embed.mlp[0].bias.grad is not None
        # Direct first-layer backward must also stay attached to autograd.
        x_dir = torch.empty(0, width, requires_grad=True)
        sparse.embed._sparse_first_layer(x_dir).sum().backward()
        assert x_dir.grad is not None
        with pytest.raises(RuntimeError):
            sparse.embed(torch.empty(0, width + 5))


def test_config_rejects_invalid_and_nan_bounds():
    import pytest

    from core.config import DataConfig, ModelConfig, TrainingConfig

    for bad_off in (0.0, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="abundance_log_offset"):
            DataConfig(
                membership_threshold=0.001, rarefaction_depth=100,
                min_richness_after_rarefaction=1, abundance_log_offset=bad_off,
                gene_dropout_rate=0.0, u_pool_sampling_max_tries=10,
            )
    for bad_drop in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="dropout"):
            ModelConfig(embed_dim=16, n_layers=1, attention_heads=2, dropout=bad_drop)
    for field in ("embedding_mlp_hidden_ratio", "classifier_mlp_hidden_ratio"):
        for bad_ratio in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=field):
                ModelConfig(
                    embed_dim=16, n_layers=1, attention_heads=2, dropout=0.0,
                    **{field: bad_ratio},
                )
    with pytest.raises(ValueError, match="validation_every_k_epochs"):
        TrainingConfig(
            learning_rate=1e-3, weight_decay=0.0, grad_clip=0.0,
            lr_scheduler_factor=0.5, lr_scheduler_patience=1, random_seed=0,
            validation_every_k_epochs=0, early_stopping_patience_m=5,
            max_epochs=10, batch_size=4, train_batches_per_epoch=0,
        )
    for bad_wd in (-1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight_decay"):
            TrainingConfig(
                learning_rate=1e-3, weight_decay=bad_wd, grad_clip=0.0,
                lr_scheduler_factor=0.5, lr_scheduler_patience=1, random_seed=0,
                validation_every_k_epochs=1, early_stopping_patience_m=5,
                max_epochs=10, batch_size=4, train_batches_per_epoch=0,
            )
    with pytest.raises(ValueError, match="lr_scheduler_factor"):
        TrainingConfig(
            learning_rate=1e-3, weight_decay=0.0, grad_clip=0.0,
            lr_scheduler_factor=1.5, lr_scheduler_patience=1, random_seed=0,
            validation_every_k_epochs=1, early_stopping_patience_m=5,
            max_epochs=10, batch_size=4, train_batches_per_epoch=0,
        )
