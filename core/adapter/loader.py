"""Checkpoint → adapter auto-detection and the adapter registry.

``load_adapter(path)`` walks a registry of ``(detector, adapter_cls)``
pairs and returns the first adapter whose ``from_checkpoint`` accepts the
path. A future model family plugs in by calling :func:`register_adapter`
at import time — no edits to existing files:

    from core.adapter.loader import register_adapter
    register_adapter(my_detector, MyAdapter)

The detector is a cheap path-shape pre-filter; the real structural
validation lives in each adapter's ``from_checkpoint`` (which raises
``CheckpointDetectionError`` when the structure doesn't match). This keeps
detection to a single ``torch.load`` per candidate adapter.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from core.adapter.base import CheckpointDetectionError, ModelAdapter, AdapterError
from core.adapter.mlm_adapter import MaskedLMAdapter

# (detector, adapter_cls). Detector takes a Path, returns True if the
# adapter should *attempt* to load it.
Detector = Callable[[Path], bool]
_REGISTRY: list[tuple[Detector, type[ModelAdapter]]] = []


def register_adapter(detector: Detector, adapter_cls: type[ModelAdapter]) -> None:
    """Register an adapter for ``load_adapter`` auto-detection.

    ``detector(path)`` is a cheap pre-filter (e.g. "is this a ``.pt`` file?").
    ``adapter_cls.from_checkpoint(path, **kw)`` does the real load and must
    raise ``CheckpointDetectionError`` if the checkpoint isn't actually
    one it can handle, so ``load_adapter`` can fall through to the next."""
    _REGISTRY.append((detector, adapter_cls))


def registered_adapters() -> list[type[ModelAdapter]]:
    """The adapter classes currently registered (in priority order)."""
    return [cls for _, cls in _REGISTRY]


def load_adapter(path: str | Path, **kwargs) -> ModelAdapter:
    """Load the right adapter for ``path``.

    Extra keyword arguments (``feature_variant``, ``device``, ``config``)
    are forwarded to the matching ``from_checkpoint``.

    Raises ``CheckpointDetectionError`` if no registered adapter matches.
    """
    p = Path(path)
    if not p.exists():
        raise CheckpointDetectionError(f"{p}: path does not exist")
    tried: list[str] = []
    for detector, adapter_cls in _REGISTRY:
        if not detector(p):
            continue
        try:
            return adapter_cls.from_checkpoint(p, **kwargs)
        except CheckpointDetectionError as exc:
            tried.append(f"{adapter_cls.__name__}: {exc}")
            continue
    detail = "; ".join(tried) if tried else "no detector matched the path shape"
    raise CheckpointDetectionError(f"No adapter could load {p}. Tried: {detail}")


# ── built-in detectors ───────────────────────────────────────────────────

def _is_mlm_checkpoint(path: Path) -> bool:
    """Masked-LM checkpoints are single ``.pt`` files (the structural check —
    ``model_state``/``state_dict`` — happens in
    ``MaskedLMAdapter.from_checkpoint``)."""
    return path.is_file() and path.suffix == ".pt"


register_adapter(_is_mlm_checkpoint, MaskedLMAdapter)


def describe_checkpoint(path) -> dict:
    """What a checkpoint says about itself, without building the model.

    Reads the record that ``core.train`` writes beside the weights: the
    architecture, the data settings, which dataset was read, the fold, the seed
    and the build that produced it. Returns flat, printable values so a set of
    runs can be put in one table and compared.

    Every field is optional. Checkpoints written before this record existed
    simply report fewer keys, and report ``complete: False``, rather than
    failing to load.
    """
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(str(path), weights_only=True, map_location="cpu")
    if not isinstance(ck, dict):
        raise AdapterError(f"{path}: not a checkpoint dict, got {type(ck).__name__}")
    model = ck.get("model_config") or {}
    data = ck.get("data_config") or {}
    train = ck.get("training_config") or {}
    ds = ck.get("dataset") or {}
    prov = ck.get("provenance") or {}
    val = ck.get("val_metrics") or {}

    out = {
        "path": str(path),
        "variant_id": ck.get("variant_id"),
        "fold": ck.get("fold"),
        "epoch": ck.get("epoch"),
        "feature_variant": ck.get("feature_variant"),
        "seed": ck.get("random_seed", train.get("random_seed")),
        # architecture
        "embed_dim": model.get("embed_dim"),
        "n_layers": model.get("n_layers"),
        "attention_heads": model.get("attention_heads"),
        "dropout": model.get("dropout"),
        # The ablation switches. Without these a results table cannot tell an
        # ablation from a baseline, which is the entire reason the table exists.
        "use_self_attention": model.get("use_self_attention", True),
        "readout": model.get("readout", "cross_attention"),
        "community_repr": model.get("community_repr", "set"),
        "gene_encoder": model.get("gene_encoder", "dense"),
        "pathway_dim": model.get("pathway_dim", 8),
        "use_abundance": model.get("use_abundance", True),
        "use_complementarity": model.get("use_complementarity", False),
        # what it was trained on
        # The DATASET's cutoff, not the config's. `data_config` is a snapshot of
        # configs/model.yaml, which holds one global value, so it says 0.001 for a
        # run on the 1% dataset. The dataset record carries the truth.
        "membership_threshold": ds.get("membership_threshold",
                                       data.get("membership_threshold")),
        "config_membership_threshold": data.get("membership_threshold"),
        "rarefaction_depth": data.get("rarefaction_depth"),
        "min_richness": data.get("min_richness_after_rarefaction"),
        "gene_dropout_rate": data.get("gene_dropout_rate"),
        "n_mask": data.get("masked_lm_n_mask"),
        "dataset_name": ds.get("name"),
        "dataset_id": ds.get("dataset_id"),
        "dataset_samples": ds.get("n_samples"),
        "dataset_motus": ds.get("n_gut_motus"),
        "dataset_identified_by": ds.get("identified_by"),
        # objective
        "k_neg": ck.get("k_neg"),
        "mining_pool_size": ck.get("mining_pool_size"),
        "temperature": ck.get("temperature"),
        # outcome: keep val_* backwards-compatible with training checkpoints that store
        # mean_*, fall back to mean_random_* for published checkpoints that only retain
        # the random-pool metrics, and also expose val_random_* explicitly.
        "val_hit_at_10": (
            val["mean_hit_at_10"]
            if val.get("mean_hit_at_10") is not None
            else val.get("mean_random_hit_at_10")
        ),
        "val_mrr": (
            val["mean_mrr"]
            if val.get("mean_mrr") is not None
            else val.get("mean_random_mrr")
        ),
        "val_loss": (
            val["mean_loss"]
            if val.get("mean_loss") is not None
            else val.get("mean_random_loss")
        ),
        "val_random_hit_at_10": val.get("mean_random_hit_at_10"),
        "val_random_mrr": val.get("mean_random_mrr"),
        "val_random_loss": val.get("mean_random_loss"),
        # build
        "git_commit": prov.get("git_commit"),
        "git_dirty": prov.get("git_dirty"),
    }
    # Does it carry a data record at all? NOT a claim that the dataset was
    # positively identified: a record resting on size and mtime still counts here.
    # `dataset_identified_by` is what says how firm the identification is.
    out["has_data_record"] = bool(data) and bool(ds)
    out["complete"] = out["has_data_record"]     # kept for callers using the old name
    return out
