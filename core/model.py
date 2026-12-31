"""The membership model.

One architecture: a permutation-invariant set encoder with a candidate
cross-attention read-out. Community members are embedded from their gene
content, self-attend to build context, and the candidate then cross-attends
to that context and is scored.

Three identity-preserving properties hold by construction:
    1. Two inputs (candidate + community).
    2. Variable-size, order-invariant community via attention with an optional
       key_padding_mask.
    3. Identity preservation: each member is embedded individually before any
       aggregation step.

Hyperparameters (embed_dim, n_layers, heads, dropout, MLP widths) come from
``configs/model.yaml`` → the ``model`` section; see ``core.config.ModelConfig``.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import torch.nn as nn

from core.config import Config, load_config


# ════════════════════════════════════════════════════════════════════════
# Community context (encode/score split)
# ════════════════════════════════════════════════════════════════════════

class CommunityContext(NamedTuple):
    """Cached community-side state, computed once per community.

    ``encode_community`` returns one of these; ``score_candidate`` consumes it
    to score one or many candidates against the same community without
    re-encoding.

    Fields:
        keys     [B, K, d]  — the enriched members the candidate cross-attends to.
        kpm      [B, K] or None — key padding mask for the cross-attention.
        x_global [B, 1]     — global log-unassigned-fraction, passed to the classifier.
        coverage [B, G] or None — fraction of the community's members carrying each
                 gene. Present only when the complementarity channel is on. Computed
                 once here rather than per candidate: it is a property of the
                 community, and score_all would otherwise recompute it 19,013 times.
    """
    keys:     torch.Tensor
    kpm:      Optional[torch.Tensor]
    x_global: torch.Tensor
    coverage: Optional[torch.Tensor] = None


# ════════════════════════════════════════════════════════════════════════
# Shared building blocks
# ════════════════════════════════════════════════════════════════════════

class EmbeddingMLP(nn.Module):
    """Per-organism embedding.

    Input is the gene-cluster feature vector concatenated with the
    log-abundance scalar:

        x_i = [f_{m_i}; log(a_{m_i} + ε)]    shape [..., n_features + 1]

    Output is a d-dimensional embedding e_i. The same MLP is applied to
    community members and to the candidate.

    The hidden width is ``round(embed_dim × hidden_ratio)`` (default ratio 1.0),
    unless an explicit ``hidden_dims`` stack is given.
    """

    def __init__(self, in_dim: int, embed_dim: int, *,
                 hidden_ratio: float = 1.0, dropout: float = 0.0,
                 hidden_dims: tuple | None = None,
                 gene_encoder: str = "dense",
                 pathway_groups: list | None = None,
                 pathway_dim: int = 8,
                 has_abundance: bool = True):
        super().__init__()
        self.gene_encoder = str(gene_encoder)
        # Whether the LAST input column is the log-abundance scalar. The sparse and
        # pathway paths both treat that column specially, so being wrong about it
        # silently mis-handles one column of every organism.
        self.has_abundance = bool(has_abundance)
        if self.gene_encoder in ("sparse", "pathway") and hidden_dims:
            raise NotImplementedError(
                f"gene_encoder={self.gene_encoder!r} assumes the default single-hidden-layer "
                f"stack; it has not been written for an explicit embedding_hidden_dims stack")
        if self.gene_encoder == "pathway":
            self._build_pathway(in_dim, embed_dim, hidden_ratio, dropout,
                                pathway_groups, pathway_dim)
            return
        if hidden_dims:                       # explicit stack: in_dim -> h1 -> ... -> embed_dim
            dims = [in_dim] + [int(h) for h in hidden_dims]
            blocks = []
            for a, b in zip(dims[:-1], dims[1:]):
                blocks += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(b)]
            blocks += [nn.Linear(dims[-1], embed_dim)]
            self.mlp = nn.Sequential(*blocks)
        else:
            h = max(1, round(embed_dim * hidden_ratio))
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, h),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(h),
                nn.Linear(h, embed_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gene_encoder == "dense":
            return self.mlp(x)
        if self.gene_encoder == "pathway":
            return self.mlp[1:](self._pathway_first_layer(x))
        return self.mlp[1:](self._sparse_first_layer(x))

    # ── pathway path ────────────────────────────────────────────────────────
    def _build_pathway(self, in_dim, embed_dim, hidden_ratio, dropout,
                       groups, pathway_dim) -> None:
        """One projection per KEGG pathway, plus the flat one for genes without a pathway.

        A single 11,063 to 256 projection mixes every gene at once, which is the most
        likely reason per-gene ablations come out a flat null: one edit vanishes into
        the blob. Here each pathway gets its own small projection and the results are
        concatenated, so an edit inside a pathway can only move that pathway's slice.

        PATHWAYS, NOT MODULES, and that was measured: of the 11,063 KOs in this feature
        space only 20% belong to a KEGG module while 57% have a pathway. Module-level
        grouping would leave four fifths of the genes in a leftover bucket doing most of
        the work, which is the flat projection again wearing a hat.

        The 43% with no pathway are NOT grouped. They keep the existing flat projection
        and are concatenated on, so the untouched part of the input behaves exactly as
        it does today. A KO in several pathways appears in each of them.
        """
        if not groups:
            raise ValueError(
                "gene_encoder='pathway' needs pathway_groups: a list of KO-column index "
                "lists, one per pathway. Build them with "
                "core.features.kegg_features.pathway_groups_for(ko_vocab), and pass the "
                "ko_vocab to build_model. They are saved into the checkpoint so a "
                "checkpoint rebuilds without the KEGG file.")
        n_genes = in_dim - 1 if self.has_abundance else in_dim
        self.pathway_dim = int(pathway_dim)
        groups = [sorted(int(i) for i in g) for g in groups]
        bad = [i for g in groups for i in g if not 0 <= i < n_genes]
        if bad:
            raise ValueError(f"pathway_groups index outside the gene columns: {bad[:5]}")
        # ONE gather of every pathway slot, then a contiguous slice per pathway. Gathering
        # per pathway instead is 10.4x a dense Linear; gathering once is 3.8x (measured on
        # CPU at 11,264 rows: dense 45.7 ms, this 172.0 ms). The cost is the gather, not
        # the arithmetic, which is the same lesson the sparse encoder taught.
        # ⚠ Both numbers are CPU. Re-measure on the GPU before committing to a long run.
        slots, spans, off = [], [], 0
        for g in groups:
            slots.extend(g)
            spans.append((off, off + len(g)))
            off += len(g)
        self.register_buffer("_pw_slots", torch.tensor(slots, dtype=torch.long))
        self._pw_spans = spans
        self.n_pathways = len(groups)
        self.pathway_w = nn.Parameter(torch.empty(off, self.pathway_dim))
        # PER-GROUP FAN-IN. Each output unit sums over ITS OWN group, not over every
        # slot, so the fan-in is that group's size. Using the total (17,740 at the real
        # vocabulary) made the std ~42x too small: measured, the pathway half of the
        # first layer carried 8.5% of the activation energy while occupying 93% of the
        # width, and LayerNorm normalises the two halves jointly, so the grouping this
        # encoder exists for barely reached the rest of the network. Group sizes span
        # 2 to 3,410 here, so one global std also let the largest pathways dominate.
        with torch.no_grad():
            for a, b in spans:
                nn.init.normal_(self.pathway_w[a:b], std=(1.0 / max(b - a, 1)) ** 0.5)
        self.pathway_b = nn.Parameter(torch.zeros(self.n_pathways * self.pathway_dim))
        # everything with no pathway keeps the flat projection, and the abundance
        # column rides along with it when there is one
        grouped = {i for g in groups for i in g}
        flat_cols = [i for i in range(n_genes) if i not in grouped]
        if self.has_abundance:
            flat_cols.append(n_genes)             # the abundance column rides along
        self.register_buffer("_pw_flat_cols", torch.tensor(flat_cols, dtype=torch.long))
        h_flat = max(1, round(embed_dim * hidden_ratio))
        self.pathway_flat = nn.Linear(len(flat_cols), h_flat)
        h_total = self.n_pathways * self.pathway_dim + h_flat
        # mlp[0] is never called on the pathway path: _pathway_first_layer replaces it.
        # It is kept so mlp[1:] indexes the same stages as the dense and sparse paths.
        self.mlp = nn.Sequential(
            nn.Identity(),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(h_total),
            nn.Linear(h_total, embed_dim),
        )

    def _pathway_first_layer(self, x: torch.Tensor) -> torch.Tensor:
        gathered = x.index_select(-1, self._pw_slots)
        parts = [gathered[..., a:b] @ self.pathway_w[a:b] for a, b in self._pw_spans]
        grouped = torch.cat(parts, dim=-1) + self.pathway_b
        return torch.cat([grouped, self.pathway_flat(x.index_select(-1, self._pw_flat_cols))],
                         dim=-1)

    # ── sparse path ─────────────────────────────────────────────────────────
    def _sparse_first_layer(self, x: torch.Tensor) -> torch.Tensor:
        """The first Linear, computed over present genes only.

        For a BINARY gene vector, ``W @ x`` is exactly the sum of the columns of W
        where the bit is set, so this is the same function as the dense matmul, not an
        approximation. Gene vectors here are strictly binary and about 8% dense (median
        842 of 11,063 set).

        ⛔ **THIS IS NOT A SPEEDUP. It was written expecting one and it is 16x SLOWER.**
        Measured on CPU, 64 organisms at the real density: dense matmul 0.49 ms, this
        path 8.8 ms, and 7.8 ms even if the indices are handed in pre-computed, so the
        cost is the gather itself and not the nonzero() call. The premise was a FLOP
        count (8% density implies ~13x less arithmetic) and FLOPs are not the
        bottleneck: a dense matmul is BLAS with perfect memory locality, an embedding
        bag is random-access gathers.

        Kept because it is exact and tested, and because the balance may differ on a
        GPU, which has not been measured. Do not enable it expecting it to be faster.

        The last input column is the log-abundance scalar, which is NOT binary and is
        handled separately as a rank-one term.

        ⛔ Exactness is the whole point. If this ever disagrees with the dense path it
        is a bug, never a result. `test_sparse_gene_encoder_matches_dense_exactly` and
        its gradient twin exist to catch that.
        """
        lin = self.mlp[0]
        if not self.has_abundance:
            # every column is a binary gene, so the whole first layer is the bag sum
            flat_all = x.reshape(-1, x.shape[-1])
            if flat_all.shape[0] == 0:
                return x.new_empty(*x.shape[:-1], lin.out_features)
            nz_all = flat_all.nonzero(as_tuple=False)
            counts_all = torch.bincount(nz_all[:, 0], minlength=flat_all.shape[0])
            off_all = torch.cat([counts_all.new_zeros(1), counts_all.cumsum(0)[:-1]])
            bagged = torch.nn.functional.embedding_bag(
                nz_all[:, 1], lin.weight.t(), off_all, mode="sum") + lin.bias
            return bagged.reshape(*x.shape[:-1], -1)
        genes, abund = x[..., :-1], x[..., -1:]
        flat = genes.reshape(-1, genes.shape[-1])
        if flat.shape[0] == 0:
            return x.new_empty(*genes.shape[:-1], lin.out_features)
        nz = flat.nonzero(as_tuple=False)
        # EmbeddingBag sums the rows of W.T it is given, per bag; bags are the flattened
        # organisms, in order, so offsets are simply where each organism's genes start.
        counts = torch.bincount(nz[:, 0], minlength=flat.shape[0])
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
        summed = torch.nn.functional.embedding_bag(
            nz[:, 1], lin.weight[:, :-1].t(), offsets, mode="sum")
        out = summed + abund.reshape(-1, 1) * lin.weight[:, -1] + lin.bias
        return out.reshape(*genes.shape[:-1], -1)


class ClassifierMLP(nn.Module):
    """Final classifier head.

    Combines the pooled community representation + candidate embedding +
    global unassigned-fraction:

        score = MLP([pooled; candidate_emb; log(U + ε)])
    """

    def __init__(self, embed_dim: int, *, hidden_ratio: float = 1.0,
                 dropout: float = 0.0, use_complementarity: bool = False):
        super().__init__()
        h = max(1, round(embed_dim * hidden_ratio))
        self.use_complementarity = bool(use_complementarity)
        in_dim = 2 * embed_dim + 1   # pooled + candidate + log_U
        if self.use_complementarity:
            in_dim += embed_dim      # + what the candidate shares and uniquely supplies
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(h),
            nn.Linear(h, 1),
        )

    def forward(
        self,
        pooled: torch.Tensor,         # [B, d]
        candidate_emb: torch.Tensor,  # [B, d]
        log_u: torch.Tensor,          # [B, 1]
        comp: Optional[torch.Tensor] = None,   # [B, d] when complementarity is on
    ) -> torch.Tensor:
        parts = [pooled, candidate_emb, log_u]
        if self.use_complementarity:
            if comp is None:
                raise ValueError("classifier was built with complementarity but got none")
            parts.insert(2, comp)
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)   # [B]


# ════════════════════════════════════════════════════════════════════════
# The model
# ════════════════════════════════════════════════════════════════════════

class MembershipModel(nn.Module):
    """Set encoder with candidate cross-attention.

    Each block is one self-attention layer over the community members
    (context building) followed by one cross-attention layer with the
    candidate as the query. ``n_layers`` blocks are stacked.
    """

    def __init__(
        self,
        in_dim: int,
        embed_dim: int,
        *,
        n_layers: int,
        n_heads: int,
        embedding_mlp_hidden_ratio: float = 1.0,
        classifier_mlp_hidden_ratio: float = 1.0,
        dropout: float = 0.0,
        embedding_hidden_dims: tuple | None = None,
        use_self_attention: bool = True,
        readout: str = "cross_attention",
        gene_encoder: str = "dense",
        use_abundance: bool = True,
        community_repr: str = "set",
        use_complementarity: bool = False,
        pathway_groups: list | None = None,
        pathway_dim: int = 8,
    ):
        super().__init__()
        # Ablation switches. Defaults reproduce the model as it was before they
        # existed, so a run that sets none of them is byte-comparable with the old
        # code. `n_layers` used to size the self- and cross-attention stacks
        # together; they are separable now.
        self.use_self_attention = bool(use_self_attention)
        self.readout = str(readout)
        # Validate here too, not only in ModelConfig: build_model_from_arch takes a
        # raw dict straight off a checkpoint, so a typo like "crossattention" would
        # otherwise fall through the branch below and silently give max pooling.
        if self.readout not in ("cross_attention", "mean", "max"):
            raise ValueError(f"readout must be cross_attention|mean|max, got {self.readout!r}")
        self.gene_encoder = str(gene_encoder)
        # ── the abundance switch ───────────────────────────────────────────
        # Callers ALWAYS pass genes + the log-abundance column, exactly as the dataset
        # stores it. Dropping it here rather than at every call site means the adapter,
        # the training loop and every eval keep working unchanged; only the model knows.
        self.use_abundance = bool(use_abundance)
        self.community_repr = str(community_repr)
        if self.community_repr not in ("set", "mean_bag"):
            raise ValueError(
                f"community_repr must be set|mean_bag, got {self.community_repr!r}")
        if self.community_repr == "mean_bag" and self.gene_encoder == "sparse":
            raise ValueError(
                "gene_encoder='sparse' assumes binary gene vectors and cannot be combined "
                "with community_repr='mean_bag' (averaged inputs are continuous)"
            )
        embed_in = in_dim if self.use_abundance else in_dim - 1
        self.embed = EmbeddingMLP(embed_in, embed_dim,
                                  hidden_ratio=embedding_mlp_hidden_ratio,
                                  dropout=dropout,
                                  hidden_dims=embedding_hidden_dims,
                                  gene_encoder=gene_encoder,
                                  pathway_groups=pathway_groups,
                                  pathway_dim=pathway_dim,
                                  has_abundance=self.use_abundance)
        # ── the complementarity channel ────────────────────────────────────
        # Everything above is squashed to d dimensions before anything meets anything
        # else, so the community's gene content is never represented in GENE space and
        # the model cannot express "the candidate carries genes the community lacks".
        # That is the cross-feeding idea the paper rests on, and it is the one thing a
        # gene-similarity lookup structurally cannot do.
        #
        # So: reduce the community to a coverage vector (what fraction of its members
        # carry each gene) and let the candidate meet it elementwise, as what it SHARES
        # (c * cov) and what it UNIQUELY SUPPLIES (c * (1 - cov)). Two projections of
        # gene length, summed, which is one Linear(2G, d) written so that neither the
        # concatenation nor a [.., 2G] temporary is ever materialised.
        #
        # ⚠ IT IS NOT FREE: 2 x G x d weights, 5.66M at G=11,063 and d=256, against a
        # 3.56M-parameter model. A run with the channel on has ~2.6x the parameters of
        # one with it off, so "it helped" and "more capacity helped" are confounded.
        # The embed_dim sweep in the plan is the control; read them together.
        self.use_complementarity = bool(use_complementarity)
        if self.use_complementarity:
            n_genes = in_dim - 1
            self.comp_shared = nn.Linear(n_genes, embed_dim)
            self.comp_unique = nn.Linear(n_genes, embed_dim, bias=False)
        n_sa = n_layers if self.use_self_attention else 0
        self.sa_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, n_heads, batch_first=True, dropout=dropout)
            for _ in range(n_sa)
        ])
        self.sa_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(n_sa)])
        n_ca = n_layers if self.readout == "cross_attention" else 0
        self.ca_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, n_heads, batch_first=True, dropout=dropout)
            for _ in range(n_ca)
        ])
        self.ca_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(n_ca)])
        self.classifier = ClassifierMLP(embed_dim,
                                        hidden_ratio=classifier_mlp_hidden_ratio,
                                        dropout=dropout,
                                        use_complementarity=self.use_complementarity)

    def _organism_input(self, x: torch.Tensor) -> torch.Tensor:
        """What the embedder sees: genes, and the abundance column only if it is on."""
        return x if self.use_abundance else x[..., :-1]

    def arch_extras(self) -> dict:
        """Architecture that is NOT in ModelConfig and must still reach the checkpoint.

        The pathway groups come from the dataset's gene vocabulary, not from the config,
        so `asdict(cfg.model)` cannot see them. They are read back off the built model
        rather than recomputed, so what the checkpoint records is exactly what the
        weights were trained against, even if the KEGG file changes afterwards.
        """
        if getattr(self.embed, "gene_encoder", "dense") != "pathway":
            return {}
        slots = self.embed._pw_slots.tolist()
        return {"pathway_groups": [slots[a:b] for a, b in self.embed._pw_spans],
                "pathway_dim": int(self.embed.pathway_dim)}

    def _collapse_to_bag(self, x_members, member_mask):
        """One token: the mean of the members' input rows, padding excluded.

        Padding must be excluded or a short community in a wide batch averages in empty
        slots, which reads as members carrying no genes and shrinks its bag toward zero
        by a factor that depends on the rest of the batch.
        """
        if member_mask is None:
            return x_members.mean(dim=1, keepdim=True), None
        w = member_mask.unsqueeze(-1).to(x_members.dtype)
        bag = (x_members * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp(min=1.0)
        keep = member_mask.any(dim=1, keepdim=True)          # False only if all padding
        return bag, keep

    def encode_community(
        self,
        x_members: torch.Tensor,                       # [B, K, in_dim]
        x_global: torch.Tensor,                        # [B, 1]
        member_mask: Optional[torch.Tensor] = None,    # [B, K] True = valid
    ) -> CommunityContext:
        """Embed members + run the self-attention context pass."""
        # ⛔ COLLAPSE BEFORE EMBEDDING, NOT AFTER. "mean_bag" is meant to ask whether the
        # community is anything more than its average gene content, so the average has to
        # be taken over the INPUTS. Averaging the embeddings instead would still give each
        # member its own pass through the encoder, which is most of what a set model buys,
        # and the control would quietly test something weaker than it claims.
        # Everything downstream is unchanged: self-attention over one token and any readout
        # over one token both reduce to that token.
        if self.community_repr == "mean_bag":
            x_members, member_mask = self._collapse_to_bag(x_members, member_mask)
        e_members = self.embed(self._organism_input(x_members))
        kpm = ~member_mask if member_mask is not None else None
        h = e_members
        # ⛔ FIX THE NaN AT ITS SOURCE, NOT AT THE READOUT. A community whose members
        # are all masked makes MultiheadAttention softmax over an all -inf row, which
        # is NaN, and that NaN then flows into the gradients of EVERY parameter through
        # the shared head, not just its own row in the batch. An earlier fix guarded the
        # max readout instead; that cleaned the forward pass for one of three readouts
        # and left 11 parameters still receiving NaN gradients.
        # Feeding such a row an all-valid mask keeps attention finite; its output is
        # meaningless, which is correct, because there is no community to encode.
        if kpm is not None:
            all_pad = kpm.all(dim=1, keepdim=True)             # [B, 1]
            kpm = kpm & ~all_pad
        for sa, norm in zip(self.sa_layers, self.sa_norms):
            sa_out, _ = sa(h, h, h, key_padding_mask=kpm)
            h = norm(h + sa_out)
        coverage = None
        if self.use_complementarity:
            # what fraction of the members carry each gene. Padding is excluded, or an
            # empty slot would read as an organism carrying nothing and dilute the
            # coverage of a small community more than a large one.
            genes = x_members[..., :-1]                       # drop log-abundance
            if member_mask is None:
                coverage = genes.mean(dim=1)
            else:
                w = member_mask.unsqueeze(-1).to(genes.dtype)
                coverage = (genes * w).sum(1) / w.sum(1).clamp(min=1.0)
        return CommunityContext(keys=h, kpm=kpm, x_global=x_global, coverage=coverage)

    def score_candidate(
        self,
        ctx: CommunityContext,
        x_candidate: torch.Tensor,                     # [B, in_dim] or [B, n_cand, in_dim]
        e_candidate: "torch.Tensor | None" = None,     # precomputed embed(), same shape [.., d]
    ) -> torch.Tensor:
        """Score one or many candidates against the cached community.

        x_candidate.shape == [B, in_dim]            → returns [B]
        x_candidate.shape == [B, n_cand, in_dim]    → returns [B, n_cand]

        ``e_candidate`` lets a caller supply ``embed(...)`` it has already computed.
        The candidate embedding does NOT depend on the community, so a caller scoring
        one catalogue against many communities -- unseen-organism placement, R1 -- can
        compute it once instead of once per community. It was 35% of a scored placement,
        measured. Purely an arithmetic saving: the value must be identical, and
        `test_a_precomputed_candidate_embedding_changes_no_score` requires it.

        ⛔ It does NOT make the whole candidate side cacheable. With
        `use_complementarity` the candidate's raw genes are combined with the COMMUNITY's
        coverage below, so `x_candidate` is still required and still community-dependent.
        """
        single = (x_candidate.dim() == 2)
        if e_candidate is None:
            e_candidate = self.embed(self._organism_input(x_candidate))   # [B, d] / [B, n, d]
        comp = None
        if self.use_complementarity:
            c = x_candidate[..., :-1]                  # the candidate's genes
            cov = ctx.coverage if single else ctx.coverage.unsqueeze(1)
            # shared = c * cov, unique = c * (1 - cov). Two projections summed is exactly
            # Linear(2G, d) on their concatenation, without ever building a [.., 2G]
            # tensor: at 19,013 candidates that concatenation alone would be 1.7 GB.
            shared = c * cov
            comp = self.comp_shared(shared) + self.comp_unique(c - shared)
        q = e_candidate.unsqueeze(1) if single else e_candidate
        if self.readout == "cross_attention":
            kpm = ctx.kpm
            if kpm is not None:                    # same all-masked guard as above
                kpm = kpm & ~kpm.all(dim=1, keepdim=True)
            for ca, norm in zip(self.ca_layers, self.ca_norms):
                ca_out, _ = ca(q, ctx.keys, ctx.keys, key_padding_mask=kpm)
                q = norm(q + ca_out)
        else:
            # Plain pooling instead of a learned read: the community is reduced the
            # same way for every candidate, so the query cannot choose what to look
            # at. Padding is excluded, or the pool would be diluted by empty slots.
            # dtype follows the keys: hard-coding float32 here breaks bf16/fp16.
            valid = ((~ctx.kpm).unsqueeze(-1).to(ctx.keys.dtype) if ctx.kpm is not None
                     else torch.ones(ctx.keys.shape[:2] + (1,), dtype=ctx.keys.dtype,
                                     device=ctx.keys.device))
            if self.readout == "mean":
                pooled_ctx = (ctx.keys * valid).sum(1) / valid.sum(1).clamp(min=1.0)
            else:                                        # max
                # A fully-masked community would max over all -inf and give NaN, and
                # one NaN row poisons the gradients of every parameter through the
                # shared head. Fall back to zeros for such rows, as mean does via its
                # clamp. Training cannot currently produce an empty community, so this
                # is a guard against a future caller, not a live bug.
                empty = valid.sum(1) == 0                                  # [B, 1]
                pooled_ctx = ctx.keys.masked_fill(valid == 0, float("-inf")).max(1).values
                pooled_ctx = torch.where(empty, torch.zeros_like(pooled_ctx), pooled_ctx)
            q = pooled_ctx.unsqueeze(1).expand_as(q)
        if single:
            pooled = q.squeeze(1)                      # [B, d]
            return self.classifier(pooled, e_candidate, ctx.x_global, comp)
        # Batched candidates: flatten (B, n_cand, d) → (B*n_cand, d) for the head.
        B, n_cand, d = q.shape
        pooled = q.reshape(B * n_cand, d)
        ec_flat = e_candidate.reshape(B * n_cand, d)
        log_u_flat = ctx.x_global.unsqueeze(1).expand(
            B, n_cand, ctx.x_global.size(-1)).reshape(B * n_cand, -1)
        comp_flat = comp.reshape(B * n_cand, d) if comp is not None else None
        scores = self.classifier(pooled, ec_flat, log_u_flat, comp_flat)
        return scores.reshape(B, n_cand)

    def forward(
        self,
        x_members: torch.Tensor,                       # [B, K, in_dim]
        x_candidate: torch.Tensor,                     # [B, in_dim] or [B, n_cand, in_dim]
        x_global: torch.Tensor,                        # [B, 1]
        member_mask: Optional[torch.Tensor] = None,    # [B, K] True = valid
    ) -> torch.Tensor:
        ctx = self.encode_community(x_members, x_global, member_mask)
        return self.score_candidate(ctx, x_candidate)


# ════════════════════════════════════════════════════════════════════════
# Factory
# ════════════════════════════════════════════════════════════════════════

def build_model(in_dim: int, config: Config | None = None, *,
                ko_vocab: list | None = None) -> MembershipModel:
    """Build the membership model from config.

    ``in_dim`` is the per-organism input dimensionality: the number of
    gene-cluster features + 1 (for the log-abundance slot). Architecture
    hyperparameters come from ``config.model`` (``configs/model.yaml``).

    ``ko_vocab`` is the dataset's gene-cluster ids, in column order. Only
    ``gene_encoder='pathway'`` needs it, to know which columns share a pathway.
    """
    cfg = config or load_config()
    m = cfg.model
    groups = None
    if m.gene_encoder == "pathway":
        if ko_vocab is None:
            raise ValueError(
                "gene_encoder='pathway' needs the dataset's gene-cluster ids: call "
                "build_model(..., ko_vocab=ds.features['cluster_ids'][variant]). Without "
                "them there is no way to know which columns belong to a pathway.")
        from core.features.kegg_features import pathway_groups_for
        groups = pathway_groups_for(list(ko_vocab))
    return MembershipModel(
        in_dim, m.embed_dim,
        n_layers=m.n_layers,
        n_heads=m.attention_heads,
        embedding_mlp_hidden_ratio=m.embedding_mlp_hidden_ratio,
        classifier_mlp_hidden_ratio=m.classifier_mlp_hidden_ratio,
        dropout=m.dropout,
        embedding_hidden_dims=m.embedding_hidden_dims,
        use_self_attention=m.use_self_attention,
        readout=m.readout,
        gene_encoder=m.gene_encoder,
        use_abundance=m.use_abundance,
        community_repr=m.community_repr,
        use_complementarity=m.use_complementarity,
        pathway_groups=groups,
        pathway_dim=m.pathway_dim,
    )


def build_model_from_arch(in_dim: int, arch: dict) -> MembershipModel:
    """Build the model from a saved architecture dict (a checkpoint's
    ``model_config``), so a checkpoint rebuilds its own exact architecture
    regardless of the current ``configs/model.yaml``.
    """
    hidden = arch.get("embedding_hidden_dims")
    # A checkpoint claiming a switch we never implemented must not quietly rebuild as
    # the default model: the weights would not match the architecture it advertises.
    # Driven by ModelConfig's own list so the two can never disagree. That list is empty
    # today, which makes this a no-op until the next switch is declared — and that is
    # exactly when it has to already be here.
    from core.config import ModelConfig
    for _name, _default in ModelConfig._NOT_YET_IMPLEMENTED.items():
        if _name in arch and arch[_name] != _default:
            raise NotImplementedError(
                f"checkpoint records {_name}={arch[_name]!r}, which is declared but not "
                f"implemented; it cannot be rebuilt faithfully")
    # The pathway groups are SAVED in the checkpoint, not recomputed from the KEGG file.
    # A checkpoint has to rebuild its own architecture years later on a machine that may
    # not have that file, and a KEGG release that regrouped one pathway would silently
    # produce a model whose weights no longer line up with its groups.
    if str(arch.get("gene_encoder", "dense")) == "pathway" and not arch.get("pathway_groups"):
        raise ValueError(
            "checkpoint says gene_encoder='pathway' but carries no pathway_groups, so its "
            "first layer cannot be rebuilt. It was written before the groups were saved.")
    return MembershipModel(
        in_dim, int(arch["embed_dim"]),
        n_layers=int(arch["n_layers"]),
        n_heads=int(arch["attention_heads"]),
        embedding_mlp_hidden_ratio=float(arch.get("embedding_mlp_hidden_ratio", 1.0)),
        classifier_mlp_hidden_ratio=float(arch.get("classifier_mlp_hidden_ratio", 1.0)),
        dropout=float(arch.get("dropout", 0.0)),
        embedding_hidden_dims=(tuple(hidden) if hidden else None),
        # Defaults match the pre-2026-08-20 model, so a checkpoint saved before
        # these switches existed rebuilds exactly as it always did.
        use_self_attention=bool(arch.get("use_self_attention", True)),
        readout=str(arch.get("readout", "cross_attention")),
        gene_encoder=str(arch.get("gene_encoder", "dense")),
        use_abundance=bool(arch.get("use_abundance", True)),
        community_repr=str(arch.get("community_repr", "set")),
        use_complementarity=bool(arch.get("use_complementarity", False)),
        pathway_groups=arch.get("pathway_groups"),
        pathway_dim=int(arch.get("pathway_dim", 8)),
    )
