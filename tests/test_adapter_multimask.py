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
