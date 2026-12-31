"""Fetch the BELONG gut model 1.0.0 from its versioned Zenodo record."""
from __future__ import annotations

import errno
import hashlib
import os
import shutil
import ssl
import sys
import time
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "https://zenodo.org/records/25827984/files"
DEFAULT_DIR = Path("weights")
CATALOGUE = "catalogue.npz"
CHECKPOINTS = tuple(f"belong-gut-p001_fold{i}_best.pt" for i in range(5))

# Pin the published SHA256SUMS in the software so validation also works offline.
# Update these together with BASE_URL and the catalogue identity for a new model.
SHA256 = {
    CATALOGUE: "57cccf832ece0981bb658acc8f60545d97bd60697203483e59b875428f403b97",
    CHECKPOINTS[0]: "ac6aff99f3a8ebabaf20c3743714ca667e78e42d18abb9d69bd46730eb749cc5",
    CHECKPOINTS[1]: "73c6012b9e03db6d6397db308cf3f9fda277b0a603686e26e8e86b6d8c381ac4",
    CHECKPOINTS[2]: "72b24da2dc0b33a96b7e4dbf33bcde41e629132a1a969b7f1e20b2a851c3a250",
    CHECKPOINTS[3]: "cb2c541963ab41e27cfdecdf61e66ee3fc0c97af950de941be9a70ae0a933f71",
    CHECKPOINTS[4]: "e221bd76b89c7a84172c10014d20855c58ebe600dc92c9493e44dfdfb0f2049c",
}
_CHUNK = 1024 * 1024
_ATTEMPTS = 5


def _matches(path: Path) -> bool:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest() == SHA256[path.name]


def _apply_umask_permissions(path: Path) -> None:
    """Apply standard readable file permissions masked by the process umask."""
    # Probe with 0o077 rather than 0o022 so a stricter process umask is never
    # temporarily weakened for concurrent threads.
    umask = os.umask(0o077)
    os.umask(umask)
    os.chmod(path, 0o666 & ~umask)


def _fetch(path: Path, temporary: Path) -> None:
    request = Request(f"{BASE_URL}/{path.name}?download=1", headers={"User-Agent": "BELONG/0.3"})
    for attempt in range(_ATTEMPTS):
        delay = 2 ** (attempt + 1)
        try:
            with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                digest = hashlib.sha256()
                bytes_read = 0
                while chunk := response.read(_CHUNK):
                    output.write(chunk)
                    digest.update(chunk)
                    bytes_read += len(chunk)
                headers = getattr(response, "headers", None)
                expected_len = headers.get("Content-Length", "") if headers else ""
                if str(expected_len).strip().isdecimal() and bytes_read < int(expected_len):
                    raise IncompleteRead(b"", int(expected_len) - bytes_read)
            if digest.hexdigest() != SHA256[path.name]:
                raise RuntimeError(f"SHA-256 mismatch for {path.name}. Download discarded.")
            return
        except (URLError, TimeoutError, ConnectionError, HTTPException, ssl.SSLError) as exc:
            retry = True
            if isinstance(exc, HTTPError):
                exc.close()
                retry = exc.code in (408, 429, 500, 502, 503, 504)
                after = exc.headers.get("Retry-After", "") if exc.headers else ""
                if after.isdecimal():
                    delay = max(delay, int(after))
            if not retry or attempt + 1 == _ATTEMPTS or delay > 120:
                raise RuntimeError(
                    f"Could not download {path.name} from Zenodo ({exc}). "
                    "Retry later. Verified files will be reused."
                ) from exc
            print(f"{path.name}: {exc}. Retrying in {delay}s.", file=sys.stderr)
            time.sleep(delay)


_HARDLINK_UNSUPPORTED = frozenset({
    errno.EPERM,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.EXDEV,
    errno.ENOSYS,
    errno.EINVAL,
})


def _install_new(temporary: Path, path: Path) -> None:
    """Install a verified file without overwriting a concurrent download."""
    try:
        os.link(temporary, path)
        return
    except OSError as exc:
        if exc.errno not in _HARDLINK_UNSUPPORTED:
            raise

    # On filesystems without hard links, reserve the name exclusively. A
    # check followed by replace() could clobber a file created in between.
    with temporary.open("rb") as source:
        output = path.open("xb")
        created = None
        try:
            with output:
                created = os.fstat(output.fileno())
                shutil.copyfileobj(source, output, length=_CHUNK)
        except BaseException:
            # A concurrent --force repair may already have replaced our copy.
            try:
                if created is not None and os.path.samestat(created, path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass
            raise


def download(directory: str | Path = DEFAULT_DIR, *, fold: int | None = None,
             force: bool = False) -> None:
    """Fetch the catalogue and selected checkpoints, verifying each before installation."""
    if fold is not None and (
        isinstance(fold, bool)
        or not isinstance(fold, int)
        or fold not in range(len(CHECKPOINTS))
    ):
        raise ValueError("fold must be between 0 and 4")
    directory = Path(directory)
    names = CHECKPOINTS if fold is None else (CHECKPOINTS[fold],)
    directory.mkdir(parents=True, exist_ok=True)
    for name in (*names, CATALOGUE):
        path = directory / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular file at {path}. Choose another --output-dir.")
        if path.exists():
            if _matches(path):
                print(f"Verified {path}", file=sys.stderr)
                continue
            if not force:
                raise ValueError(
                    f"SHA-256 mismatch for {path}. Use --force to replace it "
                    "or choose another --output-dir."
                )

        print(f"Downloading {name} from Zenodo", file=sys.stderr)
        # Stay on the destination filesystem. A failed transfer leaves no partial
        # checkpoint under the real name, even when repairing an existing file.
        with NamedTemporaryFile(dir=directory, prefix=f".{name}.", suffix=".part",
                                delete=False) as handle:
            temporary = Path(handle.name)
        try:
            _fetch(path, temporary)
            _apply_umask_permissions(temporary)
            if force:
                temporary.replace(path)
            else:
                try:
                    _install_new(temporary, path)
                except FileExistsError:
                    if path.is_symlink() or not path.is_file() or not _matches(path):
                        raise
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Verified {path}", file=sys.stderr)
