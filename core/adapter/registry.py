"""Named model registry — reference trained weights by name, not by path.

The registry lives in ``configs/models.yaml`` (committed). It maps a short name
to a checkpoint path + the feature variant + a description. The ``.pt`` files it
points at are gitignored and synced from the cluster.

    from core.adapter import load_model, list_models
    adapter = load_model()                 # the registry's `default`
    adapter = load_model("belong-gut-p001")    # a specific entry

Switching the weights an experiment uses is a one-line change (the name), or —
to move everyone at once — re-point ``default`` in ``configs/models.yaml``.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from core.adapter.base import AdapterError
from core.adapter.loader import load_adapter
from core.config import config_dir


def _registry_path() -> Path:
    return config_dir() / "models.yaml"


def _registry_root() -> Path:
    base = config_dir().parent
    return base if (base / "pyproject.toml").exists() else Path.cwd()


def _load_registry() -> dict:
    p = _registry_path()
    if not p.exists():
        raise AdapterError(f"model registry not found at {p}")
    with p.open("r") as f:
        return yaml.safe_load(f) or {}


def _resolve(name: str | None) -> tuple[str, dict]:
    reg = _load_registry()
    models = reg.get("models") or {}
    if name is None:
        name = reg.get("default")
        if not name:
            raise AdapterError(
                "no `default` model in configs/models.yaml; pass a name to load_model(...)"
            )
    if name not in models:
        avail = ", ".join(models) or "(none registered)"
        raise AdapterError(f"unknown model {name!r}. Registered: {avail}")
    return name, models[name]


def list_models() -> list[dict]:
    """List registered models: name, description, feature_variant, checkpoint
    path, whether it is the default / multi-fold, and whether the ``.pt`` is on disk.
    """
    reg = _load_registry()
    root = _registry_root()
    default = reg.get("default")
    out = []
    for name, spec in (reg.get("models") or {}).items():
        rel = str(spec["checkpoint"])
        multifold = "{fold}" in rel
        probe = rel.replace("{fold}", str(spec.get("default_fold", 0))) if multifold else rel
        out.append({
            "name": name,
            "is_default": name == default,
            "multifold": multifold,
            "description": spec.get("description", "").strip(),
            "feature_variant": spec.get("feature_variant"),
            "checkpoint": rel,
            "available": (root / probe).exists(),
        })
    return out


def load_model(name: str | None = None, *, fold: int | None = None, **overrides):
    """Load a registered model by name (see ``configs/models.yaml``).

    Resolves the checkpoint path + ``feature_variant`` and returns a ready
    ``ModelAdapter`` via :func:`load_adapter`. ``name=None`` uses the registry's
    ``default``. If the entry's path contains ``{fold}`` (a multi-fold run),
    ``fold`` selects the fold (defaults to the entry's ``default_fold``). Extra
    keyword args (``device``, ``config``, …) pass through to ``load_adapter``.
    """
    name, spec = _resolve(name)
    rel = str(spec["checkpoint"])
    if "{fold}" in rel:
        f = fold if fold is not None else spec.get("default_fold", 0)
        rel = rel.replace("{fold}", str(f))
    elif fold is not None:
        raise AdapterError(
            f"model {name!r} is a single checkpoint (no {{fold}} in its path); drop fold="
        )
    ckpt = _registry_root() / rel
    if not ckpt.exists():
        raise AdapterError(
            f"model {name!r}: checkpoint not found at {ckpt}\n"
            f"\n"
            f"The trained weights are not in git. Put the checkpoint at the path\n"
            f"above, or point `checkpoint` in configs/models.yaml at wherever you\n"
            f"keep it. The architecture runs without weights — see the README."
        )
    kwargs: dict = {}
    if spec.get("feature_variant") is not None:
        kwargs["feature_variant"] = str(spec["feature_variant"])
    kwargs.update(overrides)
    return load_adapter(ckpt, **kwargs)
