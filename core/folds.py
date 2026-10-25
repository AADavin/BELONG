"""CV fold splitting + input-dimension helpers."""
from __future__ import annotations

from core.data import CommunityDataset


#: The fold that is not a fold: train on every community, hold nothing out.
ALL_DATA_FOLD = -1


def split_fold(ds: CommunityDataset, fold: int) -> tuple[list[int], list[int]]:
    """Return (train_idxs, val_idxs) for the given fold using ds.splits.

    ``fold = ALL_DATA_FOLD`` (-1) trains on every community except a random 2%, which
    is held out purely to drive the learning-rate schedule and early stopping.

    Why 2% and why random. The schedule anneals on a plateau in held-out hit@10, and
    the five real folds only reached their best AFTER several halvings -- fold 2 at
    lr 3.1e-5. Monitoring on data the model is training on would show no plateau, the
    rate would never drop, and this model would come out worse than the ones it is
    meant to succeed. So a slice is genuinely held out; 2% is small enough to lose
    nothing and large enough to schedule on.

    ⛔ NO NUMBER FROM THIS SLICE MAY BE REPORTED. It is NOT study-grouped: the same
    studies appear in training, so it measures memorising a study, not generalising to
    one. And a model trained this way cannot demonstrate anything about unseen
    organisms, because almost nothing was unseen. It is a deliverable for people who
    want to USE the model. Every claim in the paper comes from the five real folds.
    """
    fold_assignment = ds.splits["fold_assignment"]
    if int(fold) == ALL_DATA_FOLD:
        import torch
        n = len(fold_assignment)
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(n, generator=g).tolist()
        cut = max(1, n // 50)
        return sorted(perm[cut:]), sorted(perm[:cut])
    val_idxs   = (fold_assignment == fold).nonzero(as_tuple=True)[0].tolist()
    train_idxs = (fold_assignment != fold).nonzero(as_tuple=True)[0].tolist()
    if not train_idxs or not val_idxs:
        raise ValueError(f"fold {fold} produces empty train or val split")
    return train_idxs, val_idxs


def in_dim_from_dataset(ds: CommunityDataset, feature_variant: str) -> int:
    """Per-organism input dim = n_features + 1 (for log-abundance)."""
    return ds.features[feature_variant].shape[1] + 1
