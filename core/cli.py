"""Download and run the BELONG gut model."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import pickle
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch

from core.adapter import AdapterError, load_adapter
from core.download import CATALOGUE, CHECKPOINTS, DEFAULT_DIR, download
from core.profiles import community_from_profile, read_profile

# Identity of the canonical table, including both ordered axes. Independent of
# ZIP compression, file name and timestamps.
CATALOGUE_ID = "e1a56229798ec4255532cb00af953ea4cac48b2cf56de3cc56cc406f0ddcdd08"


def catalogue_id(ids, ko_ids, features):
    digest = hashlib.sha256()
    for names in (ids, ko_ids):
        digest.update(("\n".join(names) + "\n").encode("ascii"))
    digest.update(np.ascontiguousarray(features))
    return digest.hexdigest()


def _package_version() -> str:
    try:
        return importlib.metadata.version("belong")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def load_catalogue(path):
    """Load only the exact binary reference matrix used with belong-gut-p001."""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("catalogue mismatch: expected a NumPy .npz archive")
    with archive:
        ids, kos, features = (archive[k] for k in ("motu_ids", "ko_ids", "features"))
    if (ids.shape != (16238,) or kos.shape != (11063,)
            or features.shape != (len(ids), len(kos)) or features.dtype != np.uint8
            or ids.dtype.kind != "U" or kos.dtype.kind != "U"
            or catalogue_id(ids, kos, features) != CATALOGUE_ID):
        raise ValueError("catalogue mismatch: check release, row order and KO order")
    return torch.from_numpy(features), {str(k): i for i, k in enumerate(ids)}


def demo_inputs():
    """Deterministic synthetic feature vectors. No sampled communities or real ids."""
    binary = np.random.default_rng(42).random((13, 11063)) < 0.08
    ids = [f"demo_{i}" for i in range(13)]
    features = torch.from_numpy(binary.astype(np.uint8))
    index = {key: i for i, key in enumerate(ids)}
    profile = {key: i + 1 for i, key in enumerate(ids[:-1])}
    return features, index, profile, ids[-1]


def score(adapter, features, index, profile, candidate):
    if candidate not in index:
        raise ValueError("candidate has no row in this catalogue")
    community, report = community_from_profile(profile, features, index)
    if candidate in report["members"]:
        raise ValueError("candidate already present at the membership threshold")
    value = adapter.score_candidate(features[index[candidate]], community, logits=True)
    if not math.isfinite(value):
        raise ValueError("model returned a non-finite score")
    return {"score": value, "members": community.K,
            "dropped_abundance": report["dropped_abundance"],
            "unassigned_fraction": report["unassigned_fraction"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {_package_version()}")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser(
        "download", help="Download and verify the gut model and catalogue from Zenodo",
        description="Download BELONG gut model 1.0.0 from Zenodo. Verified files are reused.",
    )
    fetch.add_argument("--output-dir", "-o", type=Path, default=DEFAULT_DIR,
                       help="Destination directory (default: ./weights)")
    fetch.add_argument("--fold", type=int, choices=range(len(CHECKPOINTS)),
                       help="Fetch one checkpoint and the catalogue (default: all five folds)")
    fetch.add_argument("--force", action="store_true",
                       help="Replace files with incorrect SHA-256 checksums after verification")
    for name, description in (("demo", "Score a synthetic example"),
                              ("score", "Score a candidate against a local profile")):
        cmd = commands.add_parser(name, help=description)
        cmd.add_argument("--weights", type=Path, default=DEFAULT_DIR / CHECKPOINTS[0],
                         help="Checkpoint path (default: %(default)s)")
        if name == "score":
            cmd.add_argument("--catalogue", type=Path, default=DEFAULT_DIR / CATALOGUE,
                             help="Reference catalogue (default: %(default)s)")
            cmd.add_argument("--profile", type=Path, required=True)
            cmd.add_argument("--candidate", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            download(args.output_dir, fold=args.fold, force=args.force)
            return
        paths = (args.weights, args.catalogue) if args.command == "score" else (args.weights,)
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Missing {path}. Run 'belong download' or specify the file path.")
        adapter = load_adapter(args.weights, device="cpu", feature_variant="20K")
        if (adapter.variant_id != "belong-gut-p001" or adapter.feature_dim != 11063
                or adapter.threshold != 0.001 or adapter.eps != 0.0001):
            raise ValueError("expected a belong-gut-p001 checkpoint and matching settings")
        if args.command == "demo":
            inputs = demo_inputs()
        else:
            inputs = (*load_catalogue(args.catalogue), read_profile(args.profile), args.candidate)
        result = score(adapter, *inputs)
        result["synthetic"] = args.command == "demo"
        print(json.dumps(result, allow_nan=False))
    except (
        OSError, EOFError, KeyError, ValueError, RuntimeError, AdapterError,
        pickle.UnpicklingError, zipfile.BadZipFile, zlib.error,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
