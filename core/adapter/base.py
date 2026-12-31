"""The plug-and-play scoring contract.

A :class:`ModelAdapter` wraps ONE trained model behind a stable,
model-agnostic interface so every downstream in-silico experiment
(knockout, longitudinal forecasting, FMT engraftment, …) calls the model
through the *same* three methods regardless of which architecture or
training regime produced the checkpoint.

The contract (per the design spec §2.1):

    score_candidate(candidate_features[D], community, held_out_index) -> float
    score_candidate_batch(candidate_features[B, D], community, ...)   -> ndarray[B]
    score_all(catalogue_features[N, D], community, ...)               -> ndarray[N]

``D`` is the *biological* feature dimension (number of gene clusters),
NOT the model's input dimension — the adapter bridges the two (the
model consumes ``D + 1`` because it appends a log-abundance slot).

All ``score_*`` return values in ``[0, 1]``. For ranking purposes the
sigmoid is monotone, so the ordering a model induces is preserved; the
probability scale is returned for a uniform, comparable readout. Each
concrete adapter applies the sigmoid exactly once — the base class never
does, so an adapter that already produces ``[0, 1]`` is not double-squashed.

``core/adapter/README.md`` is the guide: the contract, and the conventions a
new adapter has to match.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor, Sequence[float]]


# ════════════════════════════════════════════════════════════════════════
# Typed errors
# ════════════════════════════════════════════════════════════════════════

class AdapterError(ValueError):
    """An adapter was handed malformed inputs (wrong rank, mismatched
    feature dim, out-of-range index, …)."""


class CheckpointDetectionError(ValueError):
    """``load_adapter`` could not map a checkpoint to a registered
    adapter, or a checkpoint is missing the keys an adapter needs."""


# ════════════════════════════════════════════════════════════════════════
# Input coercion (numpy / torch / list → CPU float32, contiguous)
# ════════════════════════════════════════════════════════════════════════

def _as_f32(x: ArrayLike) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.detach().to(dtype=torch.float32, device="cpu")
    else:
        arr = np.asarray(x, dtype=np.float32)
        if not arr.flags.writeable or any(s < 0 for s in arr.strides):
            t = torch.from_numpy(arr.copy())
        else:
            t = torch.as_tensor(arr)
    return t.contiguous()


def as_1d_f32(x: ArrayLike, *, name: str = "features") -> torch.Tensor:
    """Coerce to a contiguous CPU float32 1-D tensor ``[D]``."""
    t = _as_f32(x)
    if t.dim() != 1:
        raise AdapterError(f"{name} must be 1-D [D], got shape {tuple(t.shape)}")
    return t


def as_2d_f32(x: ArrayLike, *, name: str = "features") -> torch.Tensor:
    """Coerce to a contiguous CPU float32 2-D tensor ``[., D]``."""
    t = _as_f32(x)
    if t.dim() != 2:
        raise AdapterError(f"{name} must be 2-D [.,D], got shape {tuple(t.shape)}")
    return t


# ════════════════════════════════════════════════════════════════════════
# Community — the family-agnostic context
# ════════════════════════════════════════════════════════════════════════

@dataclass
class Community:
    """A microbial community to score a candidate against.

    Attributes
    ----------
    member_features : [K, D]
        Biological gene-cluster feature vectors of the K community members.
    member_abundances : [K]
        Relative abundances, in the order of ``member_features``. **Passed
        through verbatim — never renormalized.** (The model derives its
        own quantities from these; renormalizing would corrupt the
        unassigned-fraction signal.)
    unassigned_fraction : float or None
        U ∈ [0, 1], the share of the sample not assigned to any member.
        The model consumes ``log(U + ε)`` as its global context and
        **holds it constant** under self-exclusion. If ``None`` it is
        derived as ``max(0, 1 - sum(member_abundances))``.

    Inputs are coerced to CPU float32 on construction; the adapter moves
    them to its own device at score time.
    """

    member_features: torch.Tensor
    member_abundances: torch.Tensor
    unassigned_fraction: Optional[float] = None

    def __post_init__(self) -> None:
        self.member_features = as_2d_f32(self.member_features, name="member_features")
        self.member_abundances = as_1d_f32(self.member_abundances, name="member_abundances")
        if self.member_abundances.shape[0] != self.member_features.shape[0]:
            raise AdapterError(
                f"member_abundances K={self.member_abundances.shape[0]} != "
                f"member_features K={self.member_features.shape[0]}"
            )
        if not torch.isfinite(self.member_features).all():
            raise AdapterError("member_features must contain only finite values")
        if not torch.isfinite(self.member_abundances).all() or (self.member_abundances < 0).any():
            raise AdapterError("member_abundances must be finite and non-negative")
        if self.unassigned_fraction is not None:
            u = float(self.unassigned_fraction)
            if not (0.0 <= u <= 1.0):
                raise AdapterError(f"unassigned_fraction must be in [0,1], got {u}")
            self.unassigned_fraction = u

    @property
    def K(self) -> int:
        return self.member_features.shape[0]

    @property
    def D(self) -> int:
        return self.member_features.shape[1]

    def effective_unassigned_fraction(self) -> float:
        """U as the model should see it: the stored value if given, else
        ``max(0, 1 - sum(abundances))``."""
        if self.unassigned_fraction is not None:
            return self.unassigned_fraction
        return float(max(0.0, 1.0 - float(self.member_abundances.sum())))


# ════════════════════════════════════════════════════════════════════════
# The adapter contract
# ════════════════════════════════════════════════════════════════════════

class ModelAdapter(ABC):
    """Stable interface across all model families.

    Subclass this for a new model family, implement the three abstract
    ``score_*`` methods plus a ``from_checkpoint`` classmethod and a
    detector, register it with ``core.adapter.register_adapter``,
    and hold it to the adapter tests in ``tests/``.
    """

    # ── metadata ─────────────────────────────────────────────────────────
    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """The biological feature dimension D this adapter expects (every
        ``*_features`` argument must have this as its last axis)."""

    @property
    @abstractmethod
    def family(self) -> str:
        """Short family tag, e.g. ``"mlm"``. Used by family-aware
        conformance checks and for diagnostics."""

    @property
    def is_deterministic(self) -> bool:
        """False if the model draws randomness during scoring (e.g. an adapter
        that samples latent state). Stochastic adapters are still reproducible
        under a fixed :meth:`seed`; see the conformance suite."""
        return True

    def seed(self, seed: int) -> None:
        """Seed the global RNG the model draws from. Call before a scoring
        op when you need bit-for-bit reproducibility from a stochastic model."""
        torch.manual_seed(int(seed))

    # ── core scoring ─────────────────────────────────────────────────────
    @abstractmethod
    def score_candidate(
        self,
        candidate_features: ArrayLike,          # [D]
        community: Community,
        held_out_index: Optional[int] = None,   # mask this member (self-exclusion)
    ) -> float:
        """Membership probability of one candidate against ``community``.

        If ``held_out_index`` is given, that community member is excluded
        from the context (use it when the candidate *is* member ``held_out_index``)."""

    @abstractmethod
    def score_candidate_batch(
        self,
        candidate_features: ArrayLike,           # [B, D]
        community: Community,
        held_out_indices: Optional[Sequence[Optional[int]]] = None,  # per-candidate, len B
    ) -> np.ndarray:
        """Vectorised :meth:`score_candidate` over B candidates against the
        same community. Returns ``ndarray[B]`` of probabilities."""

    @abstractmethod
    def score_all(
        self,
        catalogue_features: ArrayLike,           # [N, D]
        community: Community,
        member_catalogue_indices: Optional[ArrayLike] = None,  # [K] catalogue row per member
    ) -> np.ndarray:
        """Score every catalogue candidate against ``community`` → ``ndarray[N]``.

        ``member_catalogue_indices[p]`` is the catalogue row index of
        community member ``p`` (same order as ``community.member_features``),
        or a negative value if member ``p`` is not in the catalogue. When
        provided, those catalogue rows are self-excluded (scored with their
        own member masked out) so a member never ranks itself by attending
        to itself."""

    # ── shared helpers for subclasses ────────────────────────────────────
    def _check_feature_dim(self, d: int, *, where: str) -> None:
        if d != self.feature_dim:
            raise AdapterError(
                f"{where}: feature dim {d} != adapter.feature_dim {self.feature_dim}"
            )

    def _validate_holdout(self, held_out_index: int, K: int) -> None:
        if not (0 <= int(held_out_index) < K):
            raise AdapterError(
                f"held_out_index {held_out_index} out of range [0, {K})"
            )
