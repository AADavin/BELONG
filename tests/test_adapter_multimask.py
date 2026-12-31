"""score_candidate_multimask: multi-member knockout.

Masks several members at once and scores a candidate against what is left.

The load-bearing test is :func:`test_single_position_matches_score_candidate`: with exactly
one masked member, ``score_candidate_multimask`` must reproduce
``score_candidate(..., held_out_index=p)`` to ``atol=1e-6``. That is the proof the wider-mask
path did not drift from the reference scoring convention (candidate placeholder log-abundance,
members' real log-abundance, constant ``x_global``, mask-based exclusion, one sigmoid). If it
fails, the implementation is wrong.

Needs torch, so this SKIPS (not errors) on a torch-less environment.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from core.adapter import Community, MaskedLMAdapter          # noqa: E402
from core.model import MembershipModel                       # noqa: E402

D = 32


@pytest.fixture(scope="module")
def adapter_and_community():
    """A random-weight model + synthetic community — no dataset, no checkpoint
    (the offline rule). The adapter puts the model in ``eval()`` so dropout is off
    and scoring is deterministic."""
    model = MembershipModel(in_dim=D + 1, embed_dim=16, n_layers=1, n_heads=2)
    ad = MaskedLMAdapter(model, variant_id="tiny", in_dim=D + 1)

    rng = np.random.default_rng(0)
    K = 9
    feats = (rng.random((K, D)) < 0.25).astype(np.float32)
    ab = rng.random(K).astype(np.float32) * 0.05
    comm = Community(
        member_features=torch.from_numpy(feats),
        member_abundances=torch.from_numpy(ab),
        unassigned_fraction=float(1.0 - ab.sum()),
    )
    cand = (rng.random(D) < 0.25).astype(np.float32)
    return ad, comm, cand, K


def test_single_position_matches_score_candidate(adapter_and_community):
    """THE load-bearing test: one masked member must equal
    score_candidate(held_out_index=p), bit for bit (atol=1e-6)."""
    ad, comm, cand, K = adapter_and_community
    got = ad.score_candidate_multimask(cand, comm, [[p] for p in range(K)])
    want = np.array(
        [ad.score_candidate(cand, comm, held_out_index=p) for p in range(K)],
        dtype=np.float64,
    )
    assert np.allclose(got, want, atol=1e-6), f"drifted from the reference path\n got {got}\nwant {want}"


def test_empty_mask_equals_the_intact_community(adapter_and_community):
    ad, comm, cand, _K = adapter_and_community
    got = ad.score_candidate_multimask(cand, comm, [[]])
    want = ad.score_candidate(cand, comm, held_out_index=None)
    assert np.allclose(got, [want], atol=1e-6)


def test_batching_does_not_change_the_answer(adapter_and_community):
    """The sub-batch size is a performance knob; if it changes a number, the mask is
    leaking across rows."""
    ad, comm, cand, K = adapter_and_community
    sets = [[0], [1, 2], [], [3, 4, 5], [K - 1], [0, K - 1]]
    old = ad.selfexcl_batch
    try:
        ad.selfexcl_batch = 64
        a = ad.score_candidate_multimask(cand, comm, sets)
        ad.selfexcl_batch = 1
        b = ad.score_candidate_multimask(cand, comm, sets)
        ad.selfexcl_batch = 3          # a size that does not divide len(sets): catches off-by-one slicing
        c = ad.score_candidate_multimask(cand, comm, sets)
    finally:
        ad.selfexcl_batch = old
    assert np.allclose(a, b, atol=1e-6) and np.allclose(a, c, atol=1e-6)


def test_removing_more_members_actually_changes_the_score(adapter_and_community):
    """Guard against the mask being silently ignored — a bug that would make every
    knockout delta exactly 0 and the whole experiment read as 'no effect'."""
    ad, comm, cand, _K = adapter_and_community
    s = ad.score_candidate_multimask(cand, comm, [[], [0], [0, 1], [0, 1, 2]])
    assert len({round(float(x), 9) for x in s}) == 4


def test_order_and_duplicates_do_not_matter(adapter_and_community):
    """The knockout is a SET. The mass-matched sampler is best-effort and may hand back an
    unsorted list; a duplicate would signal a sampler bug but must not change the arithmetic."""
    ad, comm, cand, _K = adapter_and_community
    a = ad.score_candidate_multimask(cand, comm, [[3, 1, 2]])
    b = ad.score_candidate_multimask(cand, comm, [[1, 2, 3]])
    c = ad.score_candidate_multimask(cand, comm, [[1, 2, 2, 3, 3]])
    assert np.allclose(a, b, atol=1e-7) and np.allclose(a, c, atol=1e-7)


def test_emptying_the_community_scores_zero_not_garbage(adapter_and_community):
    ad, comm, cand, K = adapter_and_community
    s = ad.score_candidate_multimask(cand, comm, [list(range(K)), [0]])
    assert s[0] == 0.0 and s[1] != 0.0


def test_out_of_range_position_raises(adapter_and_community):
    ad, comm, cand, K = adapter_and_community
    with pytest.raises(ValueError, match="out of range"):
        ad.score_candidate_multimask(cand, comm, [[K]])


def test_abundances_and_global_context_are_untouched_by_masking(adapter_and_community):
    """The deliberate 'hole': masking must not renormalize sibling abundances or recompute
    x_global. If a future change made removal rebuild the community, x_global would shift and
    the knockout would go out of distribution — the anti-leakage device core/data.py describes."""
    ad, comm, cand, _K = adapter_and_community
    xm_before, xg_before = ad._build_community_inputs(comm)
    ad.score_candidate_multimask(cand, comm, [[0, 1, 2], [4]])
    xm_after, xg_after = ad._build_community_inputs(comm)
    assert torch.equal(xm_before, xm_after) and torch.equal(xg_before, xg_after)


def test_score_all_cache_invalidates_on_inplace_mutation(adapter_and_community):
    """In-place gene edits (e.g. knockouts) must never return stale cached scores."""
    ad, comm, _cand, _K = adapter_and_community

    cat_np = np.zeros((6, D), dtype=np.float32)
    cat_np[:, :6] = 1.0
    before_np = ad.score_all(cat_np, comm, logits=True)
    cat_np[:, :6] = 0.0
    cat_np[:, 6:18] = 1.0
    after_np = ad.score_all(cat_np, comm, logits=True)
    fresh_np = ad.score_all(cat_np.copy(), comm, logits=True)
    assert not np.allclose(before_np, after_np)
    assert np.allclose(after_np, fresh_np, atol=1e-6)

    # A read-only view over a writeable base must NOT bypass mutation checks.
    base = np.zeros((6, D), dtype=np.float32)
    base[:, :6] = 1.0
    ro_view = base.view()
    ro_view.flags.writeable = False
    before_view = ad.score_all(ro_view, comm, logits=True)
    base[:, :6] = 0.0
    base[:, 6:18] = 1.0
    after_view = ad.score_all(ro_view, comm, logits=True)
    assert not np.allclose(before_view, after_view)
    assert np.allclose(after_view, ad.score_all(base.copy(), comm, logits=True), atol=1e-6)

    cat_t = torch.zeros((6, D), dtype=torch.float32)
    cat_t[:, :6] = 1.0
    before_t = ad.score_all(cat_t, comm, logits=True)
    cat_t[:, :6] = 0.0
    cat_t[:, 6:18] = 1.0
    after_t = ad.score_all(cat_t, comm, logits=True)
    fresh_t = ad.score_all(cat_t.clone(), comm, logits=True)
    assert not np.allclose(before_t, after_t)
    assert np.allclose(after_t, fresh_t, atol=1e-6)


def test_score_all_handles_noncontiguous_and_negative_stride_arrays(adapter_and_community):
    """Non-contiguous / reversed NumPy views must score accurately without crashing or caching."""
    ad, comm, _cand, _K = adapter_and_community
    base = np.zeros((6, D), dtype=np.float32)
    base[:3, :6] = 1.0
    base[3:, 6:12] = 1.0

    rev = base[::-1]
    got_rev = ad.score_all(rev, comm, logits=True)
    want_rev = ad.score_all(np.ascontiguousarray(rev), comm, logits=True)
    assert np.allclose(got_rev, want_rev, atol=1e-6)

    fortran = np.asfortranarray(base)
    got_f = ad.score_all(fortran, comm, logits=True)
    assert ad._cat_cache_rows is None
    assert np.allclose(got_f, ad.score_all(base.copy(), comm, logits=True), atol=1e-6)


def test_score_all_cache_does_not_alias_reused_temporary_ids(adapter_and_community):
    """Consecutive temporary catalogues can reuse the same memory address (id())."""
    ad, comm, _cand, _K = adapter_and_community
    ref_ones = MaskedLMAdapter(ad.model, variant_id="tiny", in_dim=D + 1).score_all(
        np.ones((6, D), dtype=np.float32), comm, logits=True
    )
    ad.score_all(np.zeros((6, D), dtype=np.float32), comm, logits=True)
    got_ones = ad.score_all(np.ones((6, D), dtype=np.float32), comm, logits=True)
    assert np.allclose(got_ones, ref_ones, atol=1e-6)


def test_score_all_cache_reuses_owned_readonly_numpy_array(adapter_and_community):
    """Unchanged read-only NumPy catalogues reuse their prepared rows."""
    ad, comm, _cand, _K = adapter_and_community
    cat = np.zeros((6, D), dtype=np.float32)
    cat[:, :4] = 1.0
    cat.flags.writeable = False
    a = ad.score_all(cat, comm, logits=True)
    rows_first = ad._cat_cache_rows
    b = ad.score_all(cat, comm, logits=True)
    assert ad._cat_cache_rows is rows_first
    assert np.allclose(a, b, atol=1e-7)


def test_score_all_readonly_catalogue_edited_between_calls(adapter_and_community):
    ad, comm, _, _ = adapter_and_community
    cat = np.zeros((6, D), dtype=np.uint8)
    cat.flags.writeable = False
    ad.score_all(cat, comm, logits=True)
    original_rows = ad._cat_cache_rows
    cat.flags.writeable = True
    cat[:, :8] = 1
    cat.flags.writeable = False
    actual = ad.score_all(cat, comm, logits=True)
    assert ad._cat_cache_rows is not original_rows
    np.testing.assert_allclose(actual, ad.score_all(cat.copy(), comm, logits=True), atol=1e-6)


def test_score_all_inference_tensor_after_edit(adapter_and_community):
    ad, comm, _, _ = adapter_and_community
    with torch.inference_mode():
        cat = torch.zeros((6, D))
        first = ad.score_all(cat, comm, logits=True)
        cat[:, :8] = 1
        second = ad.score_all(cat, comm, logits=True)
    np.testing.assert_allclose(first, ad.score_all(torch.zeros_like(cat), comm, logits=True),
                               atol=1e-6)
    np.testing.assert_allclose(second, ad.score_all(cat.clone(), comm, logits=True), atol=1e-6)


def test_score_candidate_batch_single_member_holdout_returns_zero(adapter_and_community):
    """Holding out the sole member empties the community and must score 0.0 in both spaces."""
    ad, _comm, cand, _K = adapter_and_community
    comm_k1 = Community(torch.ones((1, D)), torch.tensor([0.5]), unassigned_fraction=0.5)
    for use_logits in (False, True):
        single = ad.score_candidate(cand, comm_k1, held_out_index=0, logits=use_logits)
        batched = ad.score_candidate_batch(
            cand[None, :], comm_k1, held_out_indices=[0], logits=use_logits
        )
        assert single == 0.0
        assert batched[0] == 0.0


def test_score_all_single_member_empty_community_and_empty_catalogue(adapter_and_community):
    """Validate member_catalogue_indices for all K, self-exclude at K==1, and handle N==0."""
    ad, comm, _cand, _K = adapter_and_community
    comm_k1 = Community(torch.ones((1, D)), torch.tensor([0.5]), unassigned_fraction=0.5)
    cat = np.zeros((3, D), dtype=np.float32)
    cat[0, :5] = 1.0
    cat[1, 5:10] = 1.0
    for use_logits in (False, True):
        scores = ad.score_all(cat, comm_k1, member_catalogue_indices=[0], logits=use_logits)
        assert scores[0] == 0.0
        assert np.isclose(
            scores[1], ad.score_candidate(cat[1], comm_k1, logits=use_logits), atol=1e-6
        )
    with pytest.raises(ValueError, match="length"):
        ad.score_all(cat, comm_k1, member_catalogue_indices=[0, 1])

    comm_k0 = Community(torch.empty((0, D)), torch.empty((0,)), unassigned_fraction=1.0)
    with pytest.raises(ValueError, match="length"):
        ad.score_all(cat, comm_k0, member_catalogue_indices=[0])
    assert np.array_equal(ad.score_all(cat, comm_k0, member_catalogue_indices=[]), np.zeros(3))

    empty = ad.score_all(np.empty((0, D), dtype=np.float32), comm)
    assert empty.shape == (0,)


def test_community_rejects_negative_and_nonfinite_inputs():
    """Negative or non-finite abundances/features must fail at construction, not produce NaNs."""
    from core.adapter import AdapterError

    with pytest.raises(AdapterError, match="non-negative"):
        Community(torch.ones((2, D)), torch.tensor([-0.1, 0.2]), unassigned_fraction=0.5)
    with pytest.raises(AdapterError, match="finite"):
        Community(torch.ones((2, D)), torch.tensor([float("nan"), 0.2]), unassigned_fraction=0.5)
    bad_feats = torch.ones((2, D))
    bad_feats[0, 0] = float("inf")
    with pytest.raises(AdapterError, match="finite"):
        Community(bad_feats, torch.tensor([0.2, 0.2]), unassigned_fraction=0.6)
