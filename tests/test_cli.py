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


def test_load_catalogue_rejects_npy_file(tmp_path):
    f = tmp_path / "array.npy"
    np.save(f, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="catalogue mismatch"):
        load_catalogue(f)


def test_cli_reports_clean_error_on_corrupt_catalogue(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from core import cli

    weights = tmp_path / "dummy.pt"
    weights.write_bytes(b"placeholder")
    sample = tmp_path / "sample.tsv"
    sample.write_text("motu_0\t10\n")
    monkeypatch.setattr(
        cli,
        "load_adapter",
        lambda path, **kw: SimpleNamespace(
            variant_id="belong-gut-p001", feature_dim=11063, threshold=0.001, eps=0.0001
        ),
    )

    zero_cat = tmp_path / "zero.npz"
    zero_cat.write_bytes(b"")
    npy_cat = tmp_path / "bad.npy"
    np.save(npy_cat, np.zeros((2, 2), dtype=np.uint8))
    trunc_zip = tmp_path / "trunc.npz"
    trunc_zip.write_bytes(b"PK\x03\x04truncated")

    # Valid ZIP container with a corrupted deflate stream (triggers zlib.error).
    import struct
    import zipfile

    bad_deflate = tmp_path / "bad_deflate.npz"
    np.savez_compressed(
        bad_deflate,
        motu_ids=np.array([f"motu_{i}" for i in range(100)]),
        ko_ids=np.array([f"K{i:05d}" for i in range(20)]),
        features=np.ones((100, 20), dtype=np.uint8),
    )
    raw = bytearray(bad_deflate.read_bytes())
    with zipfile.ZipFile(bad_deflate) as zf:
        info = zf.getinfo("motu_ids.npy")
        fn_len, ex_len = struct.unpack_from("<HH", raw, info.header_offset + 26)
        off = info.header_offset + 30 + fn_len + ex_len
    raw[off:off + 16] = b"\x06\xff\xff\x00" * 4
    bad_deflate.write_bytes(bytes(raw))

    for bad_cat in (zero_cat, npy_cat, trunc_zip, bad_deflate):
        with pytest.raises(SystemExit) as err:
            cli.main([
                "score",
                "--weights", str(weights),
                "--catalogue", str(bad_cat),
                "--profile", str(sample),
                "--candidate", "motu_1",
            ])
        assert err.value.code == 2
        assert "error:" in capsys.readouterr().err


def test_cli_version_flag(capsys):
    from core import cli

    with pytest.raises(SystemExit) as err:
        cli.main(["--version"])
    assert err.value.code == 0
    out = capsys.readouterr().out.strip()
    version = cli._package_version()
    assert version and version in out
