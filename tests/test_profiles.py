"""The profile reader has to reproduce the dataset builder's rules exactly.

Every test here pins one of those rules. They need no data: the feature table is
synthetic, because what is being checked is the arithmetic, not the biology.
"""
from __future__ import annotations

import pytest
import torch

from core.profiles import (
    MEMBERSHIP_THRESHOLD,
    UNASSIGNED_BIN,
    community_from_profile,
    read_profile,
    relative_abundances,
    select_members,
)


def _table(n_organisms=20, n_families=11):
    """A fake feature table: organism i has every family divisible by i+1."""
    feats = torch.zeros(n_organisms, n_families)
    for i in range(n_organisms):
        feats[i, :: (i + 1)] = 1.0
    index = {f"motu_{i}": i for i in range(n_organisms)}
    return feats, index


def _profile(n=12, each=1000, unassigned=0):
    p = {f"motu_{i}": float(each) for i in range(n)}
    if unassigned:
        p[UNASSIGNED_BIN] = float(unassigned)
    return p


# ── reading ──────────────────────────────────────────────────────────────

def test_read_profile_skips_comments_and_header(tmp_path):
    f = tmp_path / "p.tsv"
    f.write_text(
        "# mOTUs v4.0\n"
        "#\n"
        "consensus_taxonomy\tsample_A\n"
        "motu_1\t120\n"
        "motu_2\t0\n"
        f"{UNASSIGNED_BIN}\t45\n"
    )
    got = read_profile(f)
    assert got == {"motu_1": 120.0, "motu_2": 0.0, UNASSIGNED_BIN: 45.0}


def test_read_profile_rejects_an_empty_file(tmp_path):
    f = tmp_path / "empty.tsv"
    f.write_text("# only a comment\n")
    with pytest.raises(ValueError, match="no usable rows"):
        read_profile(f)


# ── the total includes the unassigned bin ────────────────────────────────

def test_relative_abundance_divides_by_the_whole_sample():
    """The bin is not an organism, but its reads are part of the sample."""
    rel = relative_abundances({"motu_0": 50.0, UNASSIGNED_BIN: 50.0})
    assert rel["motu_0"] == pytest.approx(0.5)


def test_dividing_by_organisms_alone_would_inflate_abundances():
    """Guards the defect directly: without the bin motu_0 would read as 1.0."""
    rel = relative_abundances({"motu_0": 10.0, UNASSIGNED_BIN: 90.0})
    assert rel["motu_0"] == pytest.approx(0.1)
    assert rel["motu_0"] != pytest.approx(1.0)


def test_a_profile_with_no_reads_is_an_error():
    with pytest.raises(ValueError, match="sums to zero"):
        relative_abundances({"motu_0": 0.0})


# ── membership ───────────────────────────────────────────────────────────

def test_the_unassigned_bin_is_never_a_member():
    rel = {"motu_0": 0.5, UNASSIGNED_BIN: 0.5}
    ids, _ = select_members(rel)
    assert ids == ["motu_0"]


def test_the_threshold_is_inclusive():
    """>= threshold, as the builder has it. Exactly 0.1% is a member."""
    ids, _ = select_members({"motu_0": MEMBERSHIP_THRESHOLD})
    assert ids == ["motu_0"]


def test_below_the_threshold_is_not_a_member():
    ids, _ = select_members({"motu_0": MEMBERSHIP_THRESHOLD / 2})
    assert ids == []


# ── building the community ───────────────────────────────────────────────

def test_abundances_are_passed_through_verbatim():
    """They are NOT renormalized to sum to 1: the model reads the real values."""
    feats, index = _table()
    profile = _profile(n=12, each=1000, unassigned=4000)
    community, report = community_from_profile(profile, feats, index)
    expected = 1000 / (12 * 1000 + 4000)
    assert community.member_abundances[0].item() == pytest.approx(expected)
    assert report["n_members"] == 12


def test_unassigned_fraction_is_everything_that_is_not_a_member():
    """Not the bin's own value: the below-threshold tail belongs there too."""
    feats, index = _table()
    profile = _profile(n=12, each=1000, unassigned=4000)
    profile["motu_15"] = 1.0                      # far below threshold
    community, _ = community_from_profile(profile, feats, index)
    total = 12 * 1000 + 4000 + 1
    assert community.unassigned_fraction == pytest.approx(1 - (12 * 1000) / total, abs=1e-6)


def test_members_keep_their_own_feature_rows():
    feats, index = _table()
    community, report = community_from_profile(_profile(), feats, index)
    for position, organism in enumerate(report["members"]):
        assert torch.equal(community.member_features[position], feats[index[organism]])


def test_an_organism_with_no_feature_row_is_dropped_and_reported():
    """Silence here would be the dangerous outcome, so the report carries it."""
    feats, index = _table()
    profile = _profile(n=12, each=1000)
    profile["not_in_catalogue"] = 3000.0
    _, report = community_from_profile(profile, feats, index)
    assert report["dropped_no_features"] == ["not_in_catalogue"]
    assert report["dropped_abundance"] == pytest.approx(3000 / (12 * 1000 + 3000))


def test_a_community_under_the_minimum_is_refused():
    feats, index = _table()
    with pytest.raises(ValueError, match="fewer than"):
        community_from_profile(_profile(n=4), feats, index)


def test_a_dropped_organism_can_push_a_community_under_the_minimum():
    """The check runs AFTER dropping, because that is what is really scored."""
    feats, index = _table(n_organisms=10)
    profile = {f"motu_{i}": 1000.0 for i in range(10)}
    profile["not_in_catalogue"] = 1000.0
    community, report = community_from_profile(profile, feats, index)
    assert report["n_members"] == 10
    with pytest.raises(ValueError):
        community_from_profile(profile, feats, index, min_members=11)


@pytest.mark.parametrize("header", [
    "consensus_taxonomy\t10042",
    "motu_id\t0001",
    "ID\t2026",
])
def test_read_profile_skips_header_with_numeric_sample_id(tmp_path, header):
    """A numeric sample ID in the header row must not be parsed as an organism count."""
    f = tmp_path / "numeric_header.tsv"
    f.write_text(f"{header}\nmotu_0\t100\nmotu_1\t200\n")
    got = read_profile(f)
    assert got == {"motu_0": 100.0, "motu_1": 200.0}


def test_read_profile_skips_whitespace_only_blank_lines(tmp_path):
    f = tmp_path / "blanks.tsv"
    f.write_text("motu_id\tcount\n   \n\t\nmotu_0\t10\n  # indented comment\nmotu_1\t20\n")
    assert read_profile(f) == {"motu_0": 10.0, "motu_1": 20.0}


def test_read_profile_rejects_header_with_empty_second_column(tmp_path):
    f = tmp_path / "bad_header.tsv"
    f.write_text("motu_id\t\nmotu_0\t10\n")
    with pytest.raises(ValueError, match="expected two columns"):
        read_profile(f)


def test_community_from_profile_validates_threshold_and_min_members():
    feats, index = _table()
    for bad_thr in (0.0, 1.0, float("nan"), 1e-50):
        with pytest.raises(ValueError, match="threshold"):
            community_from_profile(_profile(), feats, index, threshold=bad_thr)
    with pytest.raises(ValueError, match="min_members"):
        community_from_profile(_profile(), feats, index, min_members=0)
