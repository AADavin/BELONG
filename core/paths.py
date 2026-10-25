"""Directory layout — single source of truth for on-disk paths.

Every script that needs a path should import from here instead of hardcoding
string literals.

Usage::

    from core.paths import Paths
    p = Paths()
    p.dataset                # data/processed/dataset.pt
    p.training_dir("membership")
    p.experiment_dir("phylo")

"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Optional


# Top-level layout (relative to project root)
_RESULTS_REL    = "results"
_LOGS_REL       = "logs"
_DASHBOARDS_REL = "dashboards"
_DATA_PROC_REL  = "data/processed"

_TRAINING_SUBDIR    = "training"
_SMOKE_SUBDIR       = "smoke"
_EXPERIMENTS_SUBDIR = "experiments"
_TABLES_SUBDIR      = "tables"


def _detect_root(start: Optional[Path] = None) -> Path:
    """Walk up from start (or cwd) until we find Makefile + pyproject.toml."""
    cur = (start or Path.cwd()).resolve()
    for parent in [cur, *cur.parents]:
        if (parent / "Makefile").is_file() and (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError(f"Could not locate project root from {cur}")


class Paths:
    def __init__(self, root: Optional[str] = None):
        self.root = Path(root) if root else _detect_root()

    # ── Top-level ─────────────────────────────────────────────
    @property
    def results(self) -> Path:    return self.root / _RESULTS_REL
    @property
    def logs(self) -> Path:       return self.root / _LOGS_REL
    @property
    def dashboards(self) -> Path: return self.root / _DASHBOARDS_REL
    @property
    def data_proc(self) -> Path:  return self.root / _DATA_PROC_REL

    # ── Dataset & splits ──────────────────────────────────────
    @property
    def dataset(self) -> Path:    return self.data_proc / "dataset.pt"
    @property
    def splits(self) -> Path:     return self.root / "data/splits/study_grouped_5fold.json"

    # ── Training artefacts ────────────────────────────────────
    @property
    def training_root(self) -> Path: return self.results / _TRAINING_SUBDIR

    def training_dir(self, variant_id: str) -> Path:
        """e.g. variant_id='CA-1L-d256' → results/training/CA-1L-d256/"""
        return self.training_root / variant_id

    @property
    def smoke_root(self) -> Path: return self.results / _SMOKE_SUBDIR

    def smoke_dir(self, variant_id: str) -> Path:
        """Smoke artefacts live separately from production training to
        avoid mixing throwaway checkpoints with real ones.
        e.g. variant_id='CA-1L-d32' → results/smoke/CA-1L-d32/"""
        return self.smoke_root / variant_id

    # ── Experiment artefacts ──────────────────────────────────
    @property
    def experiments_root(self) -> Path: return self.results / _EXPERIMENTS_SUBDIR

    def experiment_dir(self, exp_name: str) -> Path:
        """e.g. exp_name='e0_cross_arch' → results/experiments/e0_cross_arch/"""
        return self.experiments_root / exp_name

    # ── Dashboards & tables ───────────────────────────────────
    @property
    def tables(self) -> Path: return self.dashboards / _TABLES_SUBDIR
