"""Masked-LM model adapter.

Wraps a trained ``core.model.MembershipModel`` behind the
:class:`~core.adapter.base.ModelAdapter` contract.

The masked-LM is *not* a separate architecture: ``core.masked_lm`` is only
the InfoNCE loss. The model is built by ``core.model.build_model`` and scored
through ``encode_community`` → ``score_candidate`` exactly as in ``core.train``
and ``core.eval``. This adapter mirrors those reference implementations so
scores match training/eval bit-for-bit.

Faithful conventions reproduced here (do not "fix" these — they match how
the model was trained):

  * Per-organism input is ``[features ; log(abundance + ε)]`` → ``in_dim = D + 1``.
  * **Candidates always use a placeholder log-abundance** ``log(threshold + ε)``
    (the "no abundance leak" rule, ``core.train.build_masked_lm_candidates``).
    Community members keep their *real* log-abundance.

    **Why this is correct for the validation suite — and a divergence to know about.**
    Every downstream experiment scores a candidate that is *not* an abundance-bearing
    member of the community it is scored against: the held-out focal organism (Exp 1),
    the invader (Exp 2), absentees being scored for colonisation (Exp 3), and — the one
    self-referential case — a *current* member scored with itself masked out (Exp 3
    dropout / ``score_all`` self-exclusion). In all of these the question is "does this
    gene content fit?", so the **training-time placeholder** is the faithful input — it
    matches how candidates were presented to the InfoNCE objective the model learned on.
    Note this *differs* from ``core/eval.py``'s masked-LM *recovery* eval, which for a
    masked **gut member** (its balanced-pool positive, ``tag == 0``) restores that
    member's *real* abundance as the candidate (``eval.py`` ~L400). That path is for
    measuring masked-member recovery, not for the "would-this-organism-fit" scoring the
    experiments do, so the adapter deliberately does not take it. It is the
    highest-stakes scoring convention in the adapter: read it before changing it.
  * ``x_global = log(U + ε)`` with U the community's unassigned fraction,
    **held constant** under self-exclusion.
  * Self-exclusion = ``member_mask[pos] = False`` (the masked member is
    dropped from the context; nothing else changes).
  * The model emits raw logits; ``sigmoid`` maps to ``[0, 1]``. Because the
    masked-LM is trained with InfoNCE, that probability is a *monotone
    ranking score*, not a calibrated probability — fine for every
    experiment, which all rank. Pass ``logits=True`` for raw margins.
  * Communities with K < 2 cannot have a member held out → degenerate; the
    adapter returns 0.0 for those (mirrors the K<2 zeros in ``eval.py``).

ε = ``cfg.data.abundance_log_offset`` (1e-4); the membership cutoff comes from the
CHECKPOINT (the dataset it trained on), never from ``configs/model.yaml``.
"""
from __future__ import annotations

import contextlib
import math
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

from core.config import Config, load_config
from core.model import build_model, build_model_from_arch

from core.adapter.base import (
    AdapterError,
    ArrayLike,
    CheckpointDetectionError,
    Community,
    ModelAdapter,
    as_1d_f32,
    as_2d_f32,
)

# Key under which EmbeddingMLP's first Linear stores its weight; its second
# axis is the per-organism input dim, from which D = in_dim - 1 is recovered.
#
# ⛔ IT IS NOT ALWAYS THERE, AND NOT ALWAYS RIGHT. Two of the ablation switches break
# this recovery, and both did so silently until a review caught it:
#   * gene_encoder="pathway" replaces mlp[0] with nn.Identity, so the key is ABSENT
#     and the adapter refused the checkpoint outright.
#   * use_abundance=False makes that Linear one column narrower, so the key is
#     present and gives in_dim - 1, and load_state_dict then failed on a shape
#     mismatch of exactly one.
# Both runs would have trained for sixteen hours and produced weights nothing
# downstream could open. `_recover_in_dim` asks the architecture first and only
# falls back to the weight shape.
_IN_DIM_KEY = "embed.mlp.0.weight"


def _recover_in_dim(state: dict, arch: dict | None, path) -> int:
    """The per-organism input width, including the log-abundance column.

    The weight shape is the LAST resort, because two switches change it or remove it.
    """
    if arch:
        # The pathway encoder records its own gene columns, which is the only place
        # the width survives when mlp[0] is an Identity.
        groups = arch.get("pathway_groups")
        if str(arch.get("gene_encoder", "dense")) == "pathway" and groups is not None:
            flat = int(state["embed.pathway_flat.weight"].shape[1])
            n_grouped = len({i for g in groups for i in g})
            # flat bucket = ungrouped genes (+ the abundance column, when present)
            return n_grouped + flat + (0 if arch.get("use_abundance", True) else 1)
    if _IN_DIM_KEY in state:
        w = int(state[_IN_DIM_KEY].shape[1])
        # that Linear sees genes only when abundance is off, so add the column back
        return w + (0 if (arch or {}).get("use_abundance", True) else 1)
    raise CheckpointDetectionError(
        f"{path}: cannot recover in_dim (no '{_IN_DIM_KEY}' and no usable model_config)")


class MaskedLMAdapter(ModelAdapter):
    """Adapter for a masked-LM checkpoint."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        variant_id: str,
        in_dim: int,
        membership_threshold: Optional[float] = None,
        feature_variant: Optional[str] = None,
        device: str | torch.device = "cpu",
        config: Optional[Config] = None,
        inference_chunk_size: Optional[int] = None,
        autocast_dtype: Optional[str] = None,
    ) -> None:
        self.cfg = config or load_config()
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.variant_id = str(variant_id)
        self._in_dim = int(in_dim)
        self._feature_dim = self._in_dim - 1
        self.feature_variant = feature_variant or self.cfg.features.default_variant
        self.eps = float(self.cfg.data.abundance_log_offset)
        # ⛔ THE CHECKPOINT'S THRESHOLD, NOT THE CONFIG'S. Every candidate is presented
        # at a placeholder abundance derived from the membership cutoff, and training
        # takes that cutoff from the DATASET (membership_threshold_for). Re-deriving it
        # from configs/model.yaml here served a model trained at 1% its candidates at
        # 0.1% — a placeholder no member of that dataset can have, and a log-abundance
        # off by 2.2. It is the exact train/serve mismatch core/train.py:236 warns
        # about, reintroduced one layer up. Falls back to the config only for
        # checkpoints written before the threshold was recorded.
        self.threshold = float(membership_threshold
                               if membership_threshold is not None
                               else self.cfg.data.membership_threshold)
        self.cand_log = math.log(self.threshold + self.eps)
        self._deterministic = True   # one deterministic architecture
        # ── inference throughput knobs (Tier 0; accuracy-neutral) ─────────
        # The training-time ``mining_chunk_size`` (64) caps memory during
        # gradient mining. At ``inference_mode`` there is no autograd graph,
        # so we score far larger candidate chunks per forward — score_candidate
        # is per-candidate independent (model.py:202-214, no candidate↔candidate
        # attention), so the chunk size cannot change any score. Default 8192
        # is safe on an 11 GB card (the heavy term is the [chunk, in_dim] embed
        # ≈ 0.16 GB at 8192). Override via the constructor / loader.
        if inference_chunk_size is None:
            inference_chunk_size = 8192
        self.inference_chunk_size = int(inference_chunk_size)
        # bf16/fp16 autocast for the ranking forwards (Tier 3; OFF by default —
        # only enabled behind the equivalence gate). "bf16" | "fp16" | None.
        self.autocast_dtype = (str(autocast_dtype).lower() if autocast_dtype else None)
        # GPU-resident catalogue cache: score_all is called many times with the
        # SAME catalogue object (e.g. rank_displacement: 3×N calls on one catN).
        # Cache the prepared [N, in_dim] device tensor keyed on the array's
        # identity+shape+dtype so we transfer/prepare it once, not per call.
        self._cat_cache_src = None
        self._cat_cache_key = None
        self._cat_cache_rows = None
        self._cat_cache_emb = None
        # Member self-exclusion (score_all): batch the K masked re-encodes in
        # sub-batches of this many members per encode (Tier 2). Bounds peak
        # memory: a sub-batch of B materialises a [B, K, d] embedding, so 64 is
        # safe even for the largest community (K≈391). Result-identical to the
        # per-member loop (each row carries its own mask).
        self.selfexcl_batch = 64

    # ── metadata ─────────────────────────────────────────────────────────
    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    @property
    def family(self) -> str:
        return "mlm"

    @property
    def is_deterministic(self) -> bool:
        return self._deterministic

    @property
    def in_dim(self) -> int:
        return self._in_dim

    # ── construction from a checkpoint ───────────────────────────────────
    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        feature_variant: Optional[str] = None,
        device: str | torch.device = "cpu",
        config: Optional[Config] = None,
        inference_chunk_size: Optional[int] = None,
        autocast_dtype: Optional[str] = None,
    ) -> "MaskedLMAdapter":
        """Load a masked-LM checkpoint.

        The checkpoint is a ``torch.save`` dict carrying ``variant_id`` and
        the model weights under ``model_state`` or
        ``state_dict``. ``in_dim`` is recovered from the
        weight shapes; the architecture is rebuilt with ``build_model`` and
        the weights loaded. ``feature_variant`` is metadata (defaults to
        ``cfg.features.default_variant``); what matters for correctness is
        that the catalogue you score has ``adapter.feature_dim`` columns,
        which is asserted at score time.
        """
        cfg = config or load_config()
        # Legacy training metadata may contain PyTorch's version string subclass.
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ckpt = torch.load(Path(path), map_location=device, weights_only=True)
        if not isinstance(ckpt, dict) or "variant_id" not in ckpt:
            raise CheckpointDetectionError(
                f"{path}: not a valid checkpoint (missing 'variant_id')"
            )
        state = ckpt.get("model_state")
        if state is None:
            state = ckpt.get("state_dict")
        if state is None:
            raise CheckpointDetectionError(
                f"{path}: no weights under 'model_state' or 'state_dict'"
            )
        variant_id = str(ckpt.get("variant_id", "membership"))
        # Rebuild the exact architecture the checkpoint was trained with. New
        # checkpoints carry ``model_config``; legacy ones fall back to the
        # current configs/model.yaml.
        arch = ckpt.get("model_config")
        in_dim = _recover_in_dim(state, arch, path)
        model = build_model_from_arch(in_dim, arch) if arch else build_model(in_dim=in_dim, config=cfg)
        model.load_state_dict(state)
        # what the run was actually TRAINED at; see __init__
        _data = ckpt.get("data_config") or {}
        _ds = ckpt.get("dataset") or {}
        return cls(
            model,
            variant_id=variant_id,
            in_dim=in_dim,
            membership_threshold=(_ds.get("membership_threshold")
                                  if isinstance(_ds, dict) and
                                  _ds.get("membership_threshold") is not None
                                  else _data.get("membership_threshold")),
            feature_variant=feature_variant,
            device=device,
            config=cfg,
            inference_chunk_size=inference_chunk_size,
            autocast_dtype=autocast_dtype,
        )

    # ── input assembly (mirrors core/eval.py + train_mlm.py) ──────────
    def _build_community_inputs(self, community: Community):
        """Return ``(x_members[K, in_dim], x_global[1, 1])`` on device."""
        feats = community.member_features.to(self.device)                  # [K, D]
        abund = community.member_abundances.to(self.device)                # [K]
        log_abund = torch.log(abund + self.eps).unsqueeze(1)               # [K, 1]
        x_members = torch.cat([feats, log_abund], dim=1)                   # [K, in_dim]
        u = community.effective_unassigned_fraction()
        x_global = torch.tensor(
            [[math.log(u + self.eps)]], dtype=x_members.dtype, device=self.device
        )                                                                  # [1, 1]
        return x_members, x_global

    def _candidate_rows(self, candidate_features_2d: torch.Tensor) -> torch.Tensor:
        """``[n, D] → [n, in_dim]`` by appending the placeholder log-abundance."""
        c = candidate_features_2d.to(self.device)
        log_slot = torch.full(
            (c.shape[0], 1), self.cand_log, dtype=c.dtype, device=self.device
        )
        return torch.cat([c, log_slot], dim=1)

    def _chunk_size(self, n: int) -> int:
        # Inference uses a large candidate chunk (Tier 0); chunking is
        # result-invariant (per-candidate-independent scoring), so this only
        # trades python-loop iterations for GPU batch width. 0 ⇒ no chunking.
        c = int(self.inference_chunk_size or 0)
        return min(c, n) if c > 0 else n

    def _autocast_ctx(self):
        """Autocast context for the ranking forwards (Tier 3). A no-op unless
        ``autocast_dtype`` is set AND we are on CUDA — bf16/fp16 are only safe
        on tensor-core GPUs and only enabled behind the equivalence gate."""
        if self.autocast_dtype and self.device.type == "cuda":
            dt = torch.bfloat16 if self.autocast_dtype.startswith("bf") else torch.float16
            return torch.autocast(device_type="cuda", dtype=dt)
        return contextlib.nullcontext()

    @torch.no_grad()
    def _score_logits(
        self,
        x_members: torch.Tensor,         # [K, in_dim]
        x_global: torch.Tensor,          # [1, 1]
        member_mask_1d: torch.Tensor,    # [K] bool (False = excluded/padding)
        x_cand_2d: torch.Tensor,         # [n, in_dim]
    ) -> torch.Tensor:
        """Encode the (masked) community once and score n candidates against
        it, chunked over the candidate axis. Returns logits ``[n]`` on device.

        ``no_grad`` (NOT ``inference_mode``: the latter makes outputs *inference
        tensors* that ``score_all`` cannot patch member rows into in-place — a
        ~2-5% gain not worth that fragility) + the large inference chunk are
        accuracy-neutral; the optional autocast (bf16/fp16) is gated separately."""
        mask = member_mask_1d.unsqueeze(0)                                 # [1, K]
        n = x_cand_2d.shape[0]
        out = torch.empty(n, dtype=torch.float32, device=self.device)
        if n == 0:
            return out
        chunk = self._chunk_size(n)
        with self._autocast_ctx():
            ctx = self.model.encode_community(
                x_members.unsqueeze(0), x_global, member_mask=mask
            )
            # Reuse the catalogue's embedding when this call is scoring the cached
            # catalogue itself. Identity check, not equality: a slice or a different
            # tensor must fall through to computing its own, or the scores would be
            # those of some other set of candidates.
            emb_all = (self._catalogue_embedding(x_cand_2d)
                       if x_cand_2d is self._cat_cache_rows else None)
            for c0 in range(0, n, chunk):
                c1 = min(c0 + chunk, n)
                e = None if emb_all is None else emb_all[c0:c1].unsqueeze(0)
                sc = self.model.score_candidate(
                    ctx, x_cand_2d[c0:c1].unsqueeze(0), e_candidate=e)      # [1, c]
                out[c0:c1] = sc.squeeze(0).to(torch.float32)
        return out

    def _finish(self, logits: torch.Tensor, logits_flag: bool) -> np.ndarray:
        out = logits if logits_flag else torch.sigmoid(logits)
        return out.detach().cpu().numpy().astype(np.float64)

    @staticmethod
    def _is_strictly_readonly_ndarray(arr: np.ndarray) -> bool:
        """True only when arr and every backing ndarray in its .base chain are read-only."""
        cur: object = arr
        while isinstance(cur, np.ndarray):
            if cur.flags.writeable:
                return False
            if cur.flags.owndata:
                return True
            cur = cur.base
        return False

    @classmethod
    def _catalogue_cache_key(cls, catalogue_features: ArrayLike):
        """Return a mutation-safe cache key for Tensor / ndarray inputs, or None.

        PyTorch tensors are guarded by ``_version`` (invalidated by all standard
        in-place PyTorch operations; external edits through a shared NumPy buffer
        bypass PyTorch's version counter). Strictly read-only NumPy arrays hit in
        O(1); C-contiguous writeable NumPy arrays are verified with CRC-32;
        non-contiguous writeable NumPy views and Python sequences are not cached.
        """
        if isinstance(catalogue_features, torch.Tensor):
            return (
                "torch",
                tuple(catalogue_features.shape),
                str(catalogue_features.dtype),
                str(catalogue_features.device),
                int(catalogue_features.data_ptr()),
                int(catalogue_features._version),
            )
        if isinstance(catalogue_features, np.ndarray):
            if cls._is_strictly_readonly_ndarray(catalogue_features):
                return (
                    "np_ro",
                    catalogue_features.shape,
                    str(catalogue_features.dtype),
                    int(catalogue_features.ctypes.data),
                )
            if not catalogue_features.flags.c_contiguous:
                return None
            crc = (
                0
                if catalogue_features.nbytes == 0
                else zlib.crc32(memoryview(catalogue_features).cast("B"))
            )
            return (
                "np_rw",
                catalogue_features.shape,
                str(catalogue_features.dtype),
                int(catalogue_features.ctypes.data),
                crc,
            )
        return None

    def _catalogue_rows(self, catalogue_features: ArrayLike) -> torch.Tensor:
        """Prepare (and cache) the catalogue's ``[N, in_dim]`` device tensor.

        Holds a reference to the active source object (preventing ``id()`` reuse
        after temporary arrays are freed) and guards against in-place mutations
        via ``Tensor._version``, strict read-only NumPy ownership, or CRC-32 for
        C-contiguous writeable NumPy arrays. Pass a ``torch.Tensor`` or set
        ``arr.flags.writeable = False`` on an owned NumPy catalogue for zero-copy,
        O(1) cache hits across repeated sweeps.
        """
        key = self._catalogue_cache_key(catalogue_features)
        if (
            key is not None
            and catalogue_features is self._cat_cache_src
            and self._cat_cache_key == key
            and self._cat_cache_rows is not None
        ):
            return self._cat_cache_rows
        cat = as_2d_f32(catalogue_features, name="catalogue_features")
        self._check_feature_dim(cat.shape[1], where="score_all")
        rows = self._candidate_rows(cat)                                   # [N, in_dim] on device
        # Only ONE catalogue is cached at a time: a miss OVERWRITES the previous tensor (the old one is
        # dropped, freed once unreferenced), so alternating between two catalogue objects just re-prepares
        # each call (no speedup, no unbounded GPU growth). The experiments score one catN per run → all hits.
        if key is not None:
            self._cat_cache_src = catalogue_features
            self._cat_cache_key = key
            self._cat_cache_rows = rows
            self._cat_cache_emb = None          # recomputed lazily for the new catalogue
        else:
            self._cat_cache_src = None
            self._cat_cache_key = None
            self._cat_cache_rows = None
            self._cat_cache_emb = None
        return rows

    def _catalogue_embedding(self, rows: torch.Tensor) -> "torch.Tensor | None":
        """``embed(rows)`` for the cached catalogue, computed once and reused.

        The candidate embedding does not depend on the community, so scoring one
        catalogue against many communities recomputed it every time -- 35% of a scored
        placement, measured on the organism catalogue. Both callers use `score_all`
        in a loop over communities with the same catalogue object, so both were paying it.

        Returns None when the model uses complementarity: there the candidate side mixes
        the candidate's genes with the COMMUNITY's coverage, so nothing about it is
        community-independent and there is nothing to reuse.
        """
        if getattr(self.model, "use_complementarity", False):
            return None
        if self._cat_cache_emb is None:
            with torch.no_grad(), self._autocast_ctx():
                self._cat_cache_emb = self.model.embed(
                    self.model._organism_input(rows))
        return self._cat_cache_emb

    @torch.no_grad()
    def _score_self_excluded(
        self,
        x_members: torch.Tensor,         # [K, in_dim]
        x_global: torch.Tensor,          # [1, 1]
        positions: Sequence[int],        # member positions to self-exclude (each its own mask)
        cand_rows: torch.Tensor,         # [P, in_dim] — candidate row per position
    ) -> torch.Tensor:
        """Batched member self-exclusion: for each position ``p`` score its
        candidate against the community with member ``p`` masked out — one
        encode per sub-batch instead of one per member. Result-identical to the
        per-member loop (each batch row carries an independent mask)."""
        K = int(x_members.shape[0])
        P = list(positions)
        nP = len(P)
        out = torch.empty(nP, dtype=torch.float32, device=self.device)
        sub = max(1, int(self.selfexcl_batch))
        with self._autocast_ctx():
            for s0 in range(0, nP, sub):
                s1 = min(s0 + sub, nP)
                b = s1 - s0
                xm = x_members.unsqueeze(0).expand(b, -1, -1)              # [b, K, in_dim] (view)
                xg = x_global.expand(b, -1)                               # [b, 1]
                mask = torch.ones(b, K, dtype=torch.bool, device=self.device)
                for i, p in enumerate(P[s0:s1]):
                    mask[i, int(p)] = False
                ctx = self.model.encode_community(xm, xg, member_mask=mask)
                cand = cand_rows[s0:s1].unsqueeze(1)                      # [b, 1, in_dim]
                sc = self.model.score_candidate(ctx, cand)               # [b, 1]
                out[s0:s1] = sc.squeeze(1).to(torch.float32)
        return out

    # ── public scoring ───────────────────────────────────────────────────
    def score_candidate(
        self,
        candidate_features: ArrayLike,
        community: Community,
        held_out_index: Optional[int] = None,
        *,
        logits: bool = False,
    ) -> float:
        cand = as_1d_f32(candidate_features, name="candidate_features")
        self._check_feature_dim(cand.shape[0], where="score_candidate")
        if community.K == 0:
            return 0.0
        x_members, x_global = self._build_community_inputs(community)
        mask = torch.ones(community.K, dtype=torch.bool, device=self.device)
        if held_out_index is not None:
            self._validate_holdout(held_out_index, community.K)
            if community.K < 2:
                return 0.0  # masking the only member empties the context
            mask[held_out_index] = False
        x_cand = self._candidate_rows(cand.unsqueeze(0))                   # [1, in_dim]
        logit = self._score_logits(x_members, x_global, mask, x_cand)[0]
        return float(logit) if logits else float(torch.sigmoid(logit))

    def score_candidate_batch(
        self,
        candidate_features: ArrayLike,
        community: Community,
        held_out_indices: Optional[Sequence[Optional[int]]] = None,
        *,
        logits: bool = False,
    ) -> np.ndarray:
        cand = as_2d_f32(candidate_features, name="candidate_features")
        self._check_feature_dim(cand.shape[1], where="score_candidate_batch")
        B = cand.shape[0]
        if held_out_indices is not None and len(held_out_indices) != B:
            raise ValueError(
                f"held_out_indices length {len(held_out_indices)} != B {B}"
            )
        if community.K == 0:
            return np.zeros(B, dtype=np.float64)

        x_members, x_global = self._build_community_inputs(community)
        x_cand_all = self._candidate_rows(cand)                            # [B, in_dim]
        out = torch.zeros(B, dtype=torch.float32, device=self.device)
        holds = list(held_out_indices) if held_out_indices is not None else [None] * B
        full_mask = torch.ones(community.K, dtype=torch.bool, device=self.device)

        # Candidates with no held-out member: one shared encode.
        none_idx = [i for i, h in enumerate(holds) if h is None]
        if none_idx:
            out[none_idx] = self._score_logits(
                x_members, x_global, full_mask, x_cand_all[none_idx]
            )
        # Candidates that hold out a member: group by masked position so each
        # distinct mask is encoded once.
        by_pos: dict[int, list[int]] = defaultdict(list)
        for i, h in enumerate(holds):
            if h is not None:
                self._validate_holdout(h, community.K)
                by_pos[int(h)].append(i)
        empty_mask = np.zeros(B, dtype=bool)
        for pos, idxs in by_pos.items():
            if community.K < 2:
                empty_mask[idxs] = True
                continue
            mask = full_mask.clone()
            mask[pos] = False
            out[idxs] = self._score_logits(x_members, x_global, mask, x_cand_all[idxs])
        result = self._finish(out, logits)
        if empty_mask.any():
            # Emptied-community rows read 0.0 in both spaces, matching score_candidate
            # and score_candidate_multimask (do not turn 0.0 logit into sigmoid(0)=0.5).
            result[empty_mask] = 0.0
        return result

    @torch.no_grad()
    def score_candidate_multimask(
        self,
        candidate_features: ArrayLike,            # [D] — one candidate
        community: Community,
        mask_sets: Sequence[Iterable[int]],       # N sets of member positions to remove
        *,
        logits: bool = False,
    ) -> np.ndarray:                              # [N]
        """Score one candidate against ``community`` once per entry of ``mask_sets``.

        ``mask_sets[i]`` is the set of member POSITIONS (indices into
        ``community.member_features``) excluded for score ``i``; an empty set
        scores the intact community. Returns ``ndarray[N]`` in input order.

        This is the natural generalisation of :meth:`score_candidate` from *one*
        held-out member to an arbitrary *set* — the input the R3 knockout
        experiment needs ("score this candidate against the community with these
        members gone"). It widens the private ``_score_self_excluded`` (one
        position per row) to many positions per row, and shares its ``expand``-view
        batching: because ``x_members`` is identical across rows, a whole sub-batch
        of *different* knockouts costs a single ``encode_community`` call
        (sub-batch size ``self.selfexcl_batch``).

        **Faithful masking (do not "fix").** The community inputs are built ONCE
        from the unmodified community and only the boolean member mask is flipped
        per knockout — sibling abundances stay byte-identical and
        ``x_global = log(U + ε)`` keeps its *pre-masking* value, exactly as under
        training-time masking. Rebuilding the community from the reduced member set
        would renormalize the abundances and shift ``x_global``, both going out of
        distribution and undoing the anti-leakage device ``core/data.py`` documents
        (the deliberate hole where abundances no longer sum to 1). A knockout that
        would leave fewer than one member scores ``0.0`` (mirrors
        :meth:`score_candidate`'s ``K < 2`` guard — an empty context is not a
        prediction) and is never encoded.
        """
        cand = as_1d_f32(candidate_features, name="candidate_features")
        self._check_feature_dim(cand.shape[0], where="score_candidate_multimask")
        n = len(mask_sets)
        if community.K == 0 or n == 0:
            return np.zeros(n, dtype=np.float64)

        K = int(community.K)
        # Normalise each entry to a sorted, de-duplicated position list (a knockout
        # is a SET: order and duplicates must not change the result); validate range.
        sets: list[list[int]] = []
        for i, s in enumerate(mask_sets):
            pos = sorted({int(p) for p in s})
            for p in pos:
                if not (0 <= p < K):
                    raise AdapterError(
                        f"score_candidate_multimask: mask_sets[{i}] position {p} "
                        f"out of range [0, {K})"
                    )
            sets.append(pos)

        x_members, x_global = self._build_community_inputs(community)
        cand_row = self._candidate_rows(cand.unsqueeze(0))                 # [1, in_dim]
        out = torch.zeros(n, dtype=torch.float32, device=self.device)
        # Rows whose knockout empties the community stay 0.0 and are never encoded.
        live = [i for i, pos in enumerate(sets) if K - len(pos) >= 1]
        sub = max(1, int(self.selfexcl_batch))
        with self._autocast_ctx():
            for s0 in range(0, len(live), sub):
                idxs = live[s0:s0 + sub]
                b = len(idxs)
                xm = x_members.unsqueeze(0).expand(b, -1, -1)              # [b, K, in_dim] (view)
                xg = x_global.expand(b, -1)                               # [b, 1]
                mask = torch.ones(b, K, dtype=torch.bool, device=self.device)
                for r, i in enumerate(idxs):
                    if sets[i]:
                        drop = torch.as_tensor(sets[i], dtype=torch.long, device=self.device)
                        mask[r, drop] = False
                ctx = self.model.encode_community(xm, xg, member_mask=mask)
                sc = self.model.score_candidate(ctx, cand_row.expand(b, -1))   # [b]
                sel = torch.as_tensor(idxs, dtype=torch.long, device=self.device)
                out[sel] = sc.reshape(-1).to(torch.float32)
        result = self._finish(out, logits)
        # Emptied-community rows must read 0.0 in BOTH spaces, matching
        # score_candidate's K<2 guard which returns 0.0 *before* the sigmoid.
        # _finish would otherwise map their 0.0 logit to sigmoid(0)=0.5, so force
        # them back to 0.0 (a no-op when logits=True, where they are already 0.0).
        if len(live) < n:
            dead = np.ones(n, dtype=bool)
            dead[np.asarray(live, dtype=int)] = False
            result[dead] = 0.0
        return result

    def score_all(
        self,
        catalogue_features: ArrayLike,
        community: Community,
        member_catalogue_indices: Optional[ArrayLike] = None,
        *,
        logits: bool = False,
    ) -> np.ndarray:
        # Prepared, GPU-resident, cached catalogue rows (transfer/prep once).
        x_cand_all = self._catalogue_rows(catalogue_features)              # [N, in_dim]
        N = int(x_cand_all.shape[0])

        pos, cols = [], []
        if member_catalogue_indices is not None:
            mci = np.asarray(member_catalogue_indices).reshape(-1)
            if mci.shape[0] != community.K:
                raise ValueError(
                    f"member_catalogue_indices length {mci.shape[0]} != K {community.K}"
                )
            for p in range(community.K):
                c = int(mci[p])
                if c < 0:
                    continue  # member p is not in the catalogue
                if not (0 <= c < N):
                    raise ValueError(
                        f"member_catalogue_indices[{p}]={c} out of range [0, {N})"
                    )
                pos.append(p)
                cols.append(c)

        if community.K == 0 or N == 0:
            return np.zeros(N, dtype=np.float64)

        x_members, x_global = self._build_community_inputs(community)
        full_mask = torch.ones(community.K, dtype=torch.bool, device=self.device)

        # Bulk pass: every candidate against the full community. Correct for
        # all non-members; member rows are patched below.
        out = self._score_logits(x_members, x_global, full_mask, x_cand_all)  # [N]

        # Self-exclude members: re-score each member's catalogue row with that
        # member masked out. Batched over members (one encode per sub-batch)
        # instead of one encode per member: identical result, fewer encodes.
        empty_cols: list[int] = []
        if pos:
            if community.K < 2:
                empty_cols = cols
            else:
                col_idx = torch.as_tensor(cols, dtype=torch.long, device=self.device)
                excl = self._score_self_excluded(
                    x_members, x_global, pos, x_cand_all.index_select(0, col_idx)
                )
                out[col_idx] = excl
        result = self._finish(out, logits)
        if empty_cols:
            # Masking the sole member empties the community: return 0.0 in both spaces,
            # matching score_candidate(..., held_out_index=0).
            result[empty_cols] = 0.0
        return result
