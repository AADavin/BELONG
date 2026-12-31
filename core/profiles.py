"""Turn an mOTUs profile into a Community the model can score.

The model reads gene content, but a profiler gives you organism ids and read
counts. This module is the bridge: profile in, ``Community`` out.

⛔ The constants below are the rules the training data was built with. A
community assembled by different rules is off-distribution, and the model will
score it without complaining. Change them only deliberately.

The catalogue is **mOTUs v4.0**. Ids from another version will not match the
feature table's row index.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from core.adapter import Community

#: The catalogue's bin for reads assigned to no organism. It is NOT an organism
#: and is never a community member, but it DOES count toward the sample total.
UNASSIGNED_BIN = "mOTUv4.0_unassigned"

#: An organism is a member at >= 0.1% relative abundance.
MEMBERSHIP_THRESHOLD = 0.001

#: Communities smaller than this were dropped from training.
MIN_MEMBERS = 10


_HEADER_FIRST_COL = frozenset({
    "consensus_taxonomy", "motu_id", "id", "motu", "organism",
})


def read_profile(path: str | Path) -> dict[str, float]:
    """Read a two-column profile: organism id, value.

    Supply a single sample with one row per id and an optional column header.
    Values may be read counts or relative abundances on one common scale.
    """
    out: dict[str, float] = {}
    header = False
    with open(path, encoding="utf-8-sig") as fh:
        for number, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) != 2 or not parts[0].strip() or not parts[-1].strip():
                raise ValueError(f"line {number}: expected two columns for a single sample")
            organism = parts[0].strip()
            # Detect an optional header BEFORE parsing the second column as a float:
            # metagenome sample IDs are frequently numeric (e.g. "consensus_taxonomy\t10042"),
            # which would otherwise be parsed as an organism count and distort all abundances.
            if not out and not header and organism.lower() in _HEADER_FIRST_COL:
                header = True
                continue
            try:
                value = float(parts[-1])
            except ValueError:
                raise ValueError(f"line {number}: invalid abundance") from None
            if organism in out:
                raise ValueError(f"line {number}: duplicate organism id")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"line {number}: expected a finite non-negative abundance")
            out[organism] = value
    if not out:
        raise ValueError(f"no usable rows in {path}")
    return out


def relative_abundances(profile: dict[str, float]) -> dict[str, float]:
    """Divide by the sum over EVERY row, the unassigned bin included.

    ⛔ This is the step that is easy to get wrong. Dividing by the sum over the
    organisms alone inflates every abundance by whatever proportion of the sample
    was unassigned, and that proportion is not small.
    """
    if any(not math.isfinite(v) or v < 0 for v in profile.values()):
        raise ValueError("expected finite non-negative abundances")
    total = float(sum(profile.values()))
    if not math.isfinite(total):
        raise ValueError("profile total must be finite")
    if total <= 0:
        raise ValueError("profile sums to zero: no reads")
    return {k: v / total for k, v in profile.items()}


def select_members(
    rel: dict[str, float], threshold: float = MEMBERSHIP_THRESHOLD
) -> tuple[list[str], list[float]]:
    """The organisms at or above the threshold, the unassigned bin excluded.

    Comparison is done in float32, as the dataset builder does it, so an
    organism sitting exactly on the threshold falls the same way here.
    """
    thr = np.float32(threshold)
    keep = [
        (k, v) for k, v in rel.items()
        if k != UNASSIGNED_BIN and np.float32(v) >= thr
    ]
    keep.sort(key=lambda kv: -kv[1])
    return [k for k, _ in keep], [v for _, v in keep]


def community_from_profile(
    profile: dict[str, float],
    features: torch.Tensor,
    motu_index: dict[str, int],
    *,
    threshold: float = MEMBERSHIP_THRESHOLD,
    min_members: int = MIN_MEMBERS,
) -> tuple[Community, dict]:
    """Build a ``Community`` from a profile and the organism feature table.

    ``features`` is the [n_organisms, n_gene_families] table and ``motu_index``
    maps an mOTU id to its row. Both are loaded from the separate catalogue.

    Returns the community and a report. **Read the report**: a member whose
    organism has no feature row cannot be represented, so it is dropped, and
    ``dropped_abundance`` says how much of the sample went with it. A large
    value means this profile is not well covered by the catalogue, and the score
    that follows is built on a partial community.

    The abundances are passed through verbatim. ``unassigned_fraction`` is
    1 - their sum, so everything not a member — the unassigned bin and every
    organism below the threshold — lands there, exactly as in training.
    """
    if not (0.0 < threshold < 1.0) or np.float32(threshold) <= 0.0:
        raise ValueError(f"threshold must be in (0, 1) and positive in float32, got {threshold}")
    if min_members < 1:
        raise ValueError(f"min_members must be >= 1, got {min_members}")
    rel = relative_abundances(profile)
    ids, abundances = select_members(rel, threshold)

    kept_ids, kept_ab, missing = [], [], []
    for organism, abundance in zip(ids, abundances):
        row = motu_index.get(organism)
        if row is None:
            missing.append((organism, abundance))
            continue
        kept_ids.append(organism)
        kept_ab.append(abundance)

    if len(kept_ids) < min_members:
        raise ValueError(
            f"{len(kept_ids)} members at threshold {threshold:g}, fewer than the "
            f"{min_members} training required. Communities this small were dropped "
            f"from the training set, so the model has not seen their like."
        )

    rows = torch.tensor([motu_index[o] for o in kept_ids], dtype=torch.long)
    member_features = features[rows].to(torch.float32)
    member_abundances = torch.tensor(kept_ab, dtype=torch.float32)

    community = Community(
        member_features=member_features,
        member_abundances=member_abundances,
        unassigned_fraction=max(0.0, 1.0 - math.fsum(kept_ab)),
    )
    report = {
        "members": kept_ids,
        "n_members": len(kept_ids),
        "unassigned_fraction": community.unassigned_fraction,
        "dropped_no_features": [o for o, _ in missing],
        "dropped_abundance": float(sum(a for _, a in missing)),
    }
    return community, report
