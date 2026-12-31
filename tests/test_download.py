"""Offline tests of the CLI with small, deterministic stand-ins for Zenodo files."""
from hashlib import sha256
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from core import cli, download


@pytest.fixture
def zenodo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = {name: name.encode() for name in download.SHA256}
    monkeypatch.setattr(download, "SHA256",
                        {k: sha256(v).hexdigest() for k, v in files.items()})
    calls = []

    def serve(request, timeout):
        assert timeout > 0
        name = request.full_url.split("/")[-1].split("?")[0]
        assert request.full_url == f"https://zenodo.org/records/25827984/files/{name}?download=1"
        calls.append(name)
        return BytesIO(files[name])

    monkeypatch.setattr(download, "urlopen", serve)
    monkeypatch.setattr(download, "_CHUNK", 3)
    return files, calls


def test_default_and_offline_reuse(zenodo, capsys):
    files, calls = zenodo
    cli.main(["download"])
    assert len(calls) == len(files) == 6
    assert {p.name: p.read_bytes() for p in Path("weights").iterdir()} == files
    calls.clear()
    cli.main(["download"])
    assert not calls
    assert "Verified" in capsys.readouterr().err


def test_one_fold_and_directory(zenodo):
    files, calls = zenodo
    cli.main(["download", "--fold", "3", "--output-dir", "nested/model"])
    assert set(calls) == {"belong-gut-p001_fold3_best.pt", "catalogue.npz"}
    assert not Path("weights").exists()
    for name in calls:
        assert (Path("nested/model") / name).read_bytes() == files[name]


@pytest.mark.parametrize("bad", ["-1", "5", "zero"])
def test_bad_fold(zenodo, bad):
    with pytest.raises(SystemExit) as err:
        cli.main(["download", "--fold", bad])
    assert err.value.code == 2
    assert not zenodo[1]


def test_corrupt_file_requires_force(zenodo, capsys):
    files, calls = zenodo
    cli.main(["download", "--fold", "0"])
    target = Path("weights/catalogue.npz")
    target.write_bytes(b"my local file")
    calls.clear()
    with pytest.raises(SystemExit):
        cli.main(["download", "--fold", "0"])
    assert "--force" in capsys.readouterr().err
    assert target.read_bytes() == b"my local file"
    assert not calls
    cli.main(["download", "--fold", "0", "--force"])
    assert calls == ["catalogue.npz"]
    assert target.read_bytes() == files["catalogue.npz"]


def test_failed_repair_keeps_original(zenodo):
    files, _ = zenodo
    target = Path(download.CHECKPOINTS[0])
    target.write_bytes(b"keep me")
    files[target.name] = b"bad response"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        download.download(Path("."), force=True)
    assert target.read_bytes() == b"keep me"
    assert list(Path(".").iterdir()) == [target]


def test_no_symlink_overwrite(zenodo, tmp_path):
    target = tmp_path / "elsewhere"
    target.write_bytes(b"untouched")
    link = tmp_path / download.CHECKPOINTS[0]
    link.symlink_to(target)
    with pytest.raises(ValueError, match="regular file"):
        download.download(tmp_path, force=True)
    assert link.is_symlink() and target.read_bytes() == b"untouched"
    assert not zenodo[1]


@pytest.mark.parametrize("exc", [
    HTTPError("url", 429, "rate limited", {"Retry-After": "7"}, None),
    HTTPError("url", 503, "maintenance", {}, None),
    URLError("temporary failure"), TimeoutError(), IncompleteRead(b"partial"),
])
def test_transient_retry(zenodo, monkeypatch, exc):
    serve = download.urlopen
    delays = []
    monkeypatch.setattr(download.time, "sleep", delays.append)

    def fail_once(request, timeout):
        if not delays:
            raise exc
        return serve(request, timeout)

    monkeypatch.setattr(download, "urlopen", fail_once)
    cli.main(["download", "--fold", "1"])
    assert delays == ([7] if getattr(exc, "code", None) == 429 else [2])
    assert set(zenodo[1]) == {download.CHECKPOINTS[1], download.CATALOGUE}


@pytest.mark.parametrize("code, attempts", [(404, 1), (503, 5)])
def test_http_failure_stops_and_cleans_up(zenodo, monkeypatch, capsys, code, attempts):
    calls = []

    def fail(request, timeout):
        calls.append(request)
        raise HTTPError(request.full_url, code, "unavailable", {}, None)

    monkeypatch.setattr(download, "urlopen", fail)
    monkeypatch.setattr(download.time, "sleep", lambda delay: None)
    with pytest.raises(SystemExit) as err:
        cli.main(["download"])
    assert err.value.code == 2 and len(calls) == attempts
    assert "Zenodo" in capsys.readouterr().err
    assert not list(Path("weights").iterdir())


def test_interruption_and_rerun(zenodo, monkeypatch):
    class Interrupted(BytesIO):
        def read(self, size):
            if self.tell():
                raise KeyboardInterrupt
            return super().read(size)

    files, calls = zenodo
    serve = download.urlopen

    def interrupt_second(request, timeout):
        if calls:
            return Interrupted(b"partial response")
        return serve(request, timeout)

    monkeypatch.setattr(download, "urlopen", interrupt_second)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["download"])
    assert list(Path("weights").iterdir()) == [Path("weights") / download.CHECKPOINTS[0]]
    monkeypatch.setattr(download, "urlopen", serve)
    cli.main(["download"])
    assert len(calls) == 6 and set(calls) == set(files)


def test_missing_demo_file_explains_download(zenodo, capsys):
    with pytest.raises(SystemExit):
        cli.main(["demo"])
    assert "belong download" in capsys.readouterr().err
    assert not zenodo[1]


def test_default_paths_and_custom_paths(zenodo, monkeypatch):
    from types import SimpleNamespace

    loaded = []
    catalogues = []

    def load(path, **kwargs):
        loaded.append(path)
        return SimpleNamespace(variant_id="belong-gut-p001", feature_dim=11063,
                               threshold=0.001, eps=0.0001)

    def catalogue(path):
        catalogues.append(path)
        return None, None

    monkeypatch.setattr(cli, "load_adapter", load)
    monkeypatch.setattr(cli, "load_catalogue", catalogue)
    monkeypatch.setattr(cli, "score", lambda *args: {})
    Path("sample.tsv").write_text("example\t3\n")
    cli.main(["download"])
    cli.main(["download", "--fold", "3", "-o", "models"])
    zenodo[1].clear()
    args = ["score", "--profile", "sample.tsv", "--candidate", "other"]
    cli.main(["demo"])
    cli.main(args)
    cli.main(args + ["--weights", f"models/{download.CHECKPOINTS[3]}",
                     "--catalogue", "models/catalogue.npz"])
    assert loaded == [Path("weights") / download.CHECKPOINTS[0]] * 2 + [
        Path("models") / download.CHECKPOINTS[3]
    ]
    assert catalogues == [Path("weights/catalogue.npz"), Path("models/catalogue.npz")]
    assert not zenodo[1]


def test_download_accepts_str_directory_and_sets_readable_permissions(zenodo, tmp_path):
    import os
    import stat

    out_dir = tmp_path / "str_weights"
    download.download(str(out_dir), fold=0)
    umask = os.umask(0o077)
    os.umask(umask)
    expected_mode = 0o666 & ~umask
    for name in (download.CHECKPOINTS[0], download.CATALOGUE):
        mode = stat.S_IMODE((out_dir / name).stat().st_mode)
        assert mode == expected_mode, f"{name} mode {oct(mode)} != {oct(expected_mode)}"


@pytest.mark.parametrize("bad", [True, False, 0.0, 1.0])
def test_download_rejects_non_int_and_bool_fold(zenodo, bad):
    with pytest.raises(ValueError, match="fold must be between 0 and 4"):
        download.download(Path("weights"), fold=bad)
    assert not zenodo[1]


def test_download_retries_on_ssl_error_and_truncated_content_length(zenodo, monkeypatch):
    import ssl

    serve = download.urlopen
    delays = []
    monkeypatch.setattr(download.time, "sleep", delays.append)

    class TruncatedResponse(BytesIO):
        headers = {"Content-Length": "9999"}

    attempts = {"n": 0}

    def flaky(request, timeout):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ssl.SSLError("TLS stream reset")
        if attempts["n"] == 2:
            return TruncatedResponse(b"short")
        return serve(request, timeout)

    monkeypatch.setattr(download, "urlopen", flaky)
    download.download(Path("weights"), fold=2)
    assert delays == [2, 4]
    ckpt_name = download.CHECKPOINTS[2]
    assert (Path("weights") / ckpt_name).read_bytes() == zenodo[0][ckpt_name]


@pytest.mark.parametrize("err_code", ["ENOTSUP", "ENOSYS", "EINVAL"])
def test_download_falls_back_when_hardlinks_unsupported(zenodo, monkeypatch, err_code):
    import errno

    code = getattr(errno, err_code)

    def no_hardlink(src, dst):
        raise OSError(code, "hard links not supported")

    monkeypatch.setattr(download.os, "link", no_hardlink)
    download.download(Path("weights"), fold=0)
    ckpt = download.CHECKPOINTS[0]
    cat = download.CATALOGUE
    assert (Path("weights") / ckpt).read_bytes() == zenodo[0][ckpt]
    assert (Path("weights") / cat).read_bytes() == zenodo[0][cat]


def test_download_hardlink_fallback_never_clobbers_broken_symlink(zenodo, monkeypatch, tmp_path):
    """If a broken symlink appears concurrently when hardlinks are unsupported,
    the fallback must refuse to overwrite it."""
    import errno

    broken = tmp_path / download.CHECKPOINTS[0]

    def race_broken_symlink(src, dst):
        broken.symlink_to(tmp_path / "nonexistent_target")
        raise OSError(errno.ENOSYS, "hard links not supported")

    monkeypatch.setattr(download.os, "link", race_broken_symlink)
    with pytest.raises(FileExistsError):
        download.download(tmp_path, fold=0)
    assert broken.is_symlink()


def test_download_fallback_concurrent_writer(zenodo, monkeypatch, tmp_path):
    """Another writer wins the race after the last negative existence check."""
    import errno

    target = tmp_path / download.CHECKPOINTS[0]
    exists = Path.exists
    winner = b"concurrent file"

    def no_link(src, dst):
        target.write_bytes(winner)
        # Reproduce the stale result of checking immediately before creation.
        monkeypatch.setattr(Path, "exists", lambda p: False if p == target else exists(p))
        raise OSError(errno.ENOTSUP, "hard links not supported")

    monkeypatch.setattr(download.os, "link", no_link)
    with pytest.raises(FileExistsError):
        download.download(tmp_path, fold=0)
    assert target.read_bytes() == winner
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("repaired", [False, True])
def test_download_fallback_copy_failure(zenodo, monkeypatch, tmp_path, repaired):
    import errno

    target = tmp_path / download.CHECKPOINTS[0]

    def no_link(src, dst):
        raise OSError(errno.ENOTSUP, "hard links not supported")

    def fail_copy(source, output, length):
        output.write(b"partial")
        if repaired:
            repair = tmp_path / "repair"
            repair.write_bytes(zenodo[0][target.name])
            repair.replace(target)
        raise OSError("disk full")

    monkeypatch.setattr(download.os, "link", no_link)
    monkeypatch.setattr(download.shutil, "copyfileobj", fail_copy)
    with pytest.raises(OSError, match="disk full"):
        download.download(tmp_path, fold=0)
    if repaired:
        assert target.read_bytes() == zenodo[0][target.name]
    else:
        assert not target.exists()
    assert not list(tmp_path.glob("*.part"))
