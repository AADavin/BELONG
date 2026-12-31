import numpy as np
import pytest
import torch

from core.cli import catalogue_id, demo_inputs, load_catalogue, score
from core.profiles import read_profile, community_from_profile


@pytest.mark.parametrize("line", [
    "bad\t-1", "bad\tnan", "bad\tinf", "bad\t1\t2", "bad\ttext",
    "bad\t3\nbad\t4", "bad", "bad\t",
])
def test_malformed_rows_are_not_silently_normalised(tmp_path, line):
    f = tmp_path / "sample.tsv"
    f.write_text("motu_id\tcount\nok\t2\n" + line + "\n")
    with pytest.raises(ValueError):
        read_profile(f)


def test_axis_identity():
    ids = ["a", "b"]
    cols = ["k1", "k2"]
    x = np.eye(2, dtype=np.uint8)
    h = catalogue_id(ids, cols, x)
    assert h != catalogue_id(ids[::-1], cols, x)
    assert h != catalogue_id(ids, cols[::-1], x)
    assert h != catalogue_id(ids, cols, x[::-1])


def test_wrong_catalogue(tmp_path):
    f = tmp_path / "catalogue.npz"
    np.savez(f, motu_ids=["a"], ko_ids=["b"], features=[[1]])
    with pytest.raises(ValueError, match="catalogue mismatch"):
        load_catalogue(f)


def test_candidate_checks():
    f, i, p, c = demo_inputs()
    with pytest.raises(ValueError, match="already present"):
        score(None, f, i, p, "demo_0")
    with pytest.raises(ValueError, match="no row"):
        score(None, f, i, p, "unknown")
    assert c not in p
    community, _ = community_from_profile(p, f, i)
    assert community.K == 12 and community.D == 11063
    assert community.member_features.dtype == torch.float32
