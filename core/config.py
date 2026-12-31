"""Configuration loader.

Source of truth for hyperparameter VALUES:    configs/model.yaml
What those values mean is documented on each field below.

Do NOT hardcode any hyperparameters in other core/ modules. Read from
the config via load_config().



Usage::

    from core.config import load_config

    cfg = load_config()
    cfg.data.rarefaction_depth   # 10000
    cfg.model.embed_dim          # 256

Tests can pass a custom path or a custom dict::

    cfg = load_config(path=Path("configs/model_tiny.yaml"))
    cfg = Config.from_dict({"data": {...}, ...})
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


# ────────────────────────────────────────────────────────────────────────
# Section dataclasses (one per top-level YAML section)
# ────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DataConfig:
    membership_threshold:           float
    rarefaction_depth:              int
    min_richness_after_rarefaction: int
    abundance_log_offset:           float
    gene_dropout_rate:              float
    u_pool_sampling_max_tries:      int
    masked_lm_n_mask:               int = 2   # members hidden per masked-LM triple (default 2 = target + 1 confounder)

    def __post_init__(self) -> None:
        if not 0 < self.membership_threshold < 1:
            raise ValueError(f"membership_threshold must be in (0,1), got {self.membership_threshold}")
        if self.rarefaction_depth <= 0:
            raise ValueError(f"rarefaction_depth must be > 0, got {self.rarefaction_depth}")
        if self.min_richness_after_rarefaction < 1:
            raise ValueError("min_richness_after_rarefaction must be >= 1")
        if not (math.isfinite(self.abundance_log_offset) and self.abundance_log_offset > 0):
            raise ValueError(
                f"abundance_log_offset must be finite and > 0, got {self.abundance_log_offset}"
            )
        if not 0 <= self.gene_dropout_rate < 1:
            raise ValueError(f"gene_dropout_rate must be in [0, 1), got {self.gene_dropout_rate}")
        if self.u_pool_sampling_max_tries < 1:
            raise ValueError("u_pool_sampling_max_tries must be >= 1")
        if self.masked_lm_n_mask < 2:
            raise ValueError(f"masked_lm_n_mask must be >= 2 (target + >=1 confounder), got {self.masked_lm_n_mask}")


@dataclass(frozen=True)
class ModelConfig:
    """The single membership architecture (see core.model.MembershipModel)."""
    embed_dim:                    int
    n_layers:                     int
    attention_heads:              int
    dropout:                      float
    embedding_mlp_hidden_ratio:   float = 1.0
    classifier_mlp_hidden_ratio:  float = 1.0
    embedding_hidden_dims:        tuple | None = None
    # ── Ablation switches. Every default reproduces the pre-2026-08-20 model. ──
    use_self_attention:           bool = True
    readout:                      str = "cross_attention"   # | "mean" | "max"
    use_abundance:                bool = True
    #: "set" = one token per member (the trained model). "mean_bag" collapses the
    #: community to ONE token, the masked mean of its members' inputs — the natural
    #: null for a set model. If it ties, the permutation-invariant machinery buys
    #: nothing.
    community_repr:               str = "set"
    gene_encoder:                 str = "dense"             # | "sparse" | "pathway"
    use_complementarity:          bool = False
    pathway_dim:                  int = 8    # width per pathway group

    #: Empty since 2026-08-21: every declared switch is wired up. Kept because it is
    #: the right place for the next one, and because the rule it encodes still holds.
    #: Declared in the config and NOT yet implemented. Setting any of these to a
    #: non-default value must fail loudly: nothing in ``core/`` reads them, so the
    #: model would be the default one while the checkpoint recorded the ablation.
    #: A checkpoint that documents an architecture it does not have is worse than
    #: no switch at all. Delete an entry here the moment its switch is wired up.
    # NO type annotation: annotating it makes it a dataclass FIELD with a mutable
    # default, which dataclasses reject outright.
    _NOT_YET_IMPLEMENTED = {}

    def __post_init__(self) -> None:
        for name, default in self._NOT_YET_IMPLEMENTED.items():
            if getattr(self, name) != default:
                raise NotImplementedError(
                    f"model.{name} is declared but not implemented yet, so setting it to "
                    f"{getattr(self, name)!r} would train the default model and record "
                    f"{getattr(self, name)!r} in the checkpoint. Leave it at {default!r}.")
        if self.readout not in ("cross_attention", "mean", "max"):
            raise ValueError(f"readout must be cross_attention|mean|max, got {self.readout!r}")
        if self.community_repr not in ("set", "mean_bag"):
            raise ValueError(f"community_repr must be set|mean_bag, got {self.community_repr!r}")
        if self.gene_encoder not in ("dense", "sparse", "pathway"):
            raise ValueError(f"gene_encoder must be dense|sparse|pathway, got {self.gene_encoder!r}")
        if self.community_repr == "mean_bag" and self.gene_encoder == "sparse":
            raise ValueError(
                "gene_encoder='sparse' assumes binary gene vectors and cannot be combined "
                "with community_repr='mean_bag' (averaged inputs are continuous)"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.pathway_dim <= 0:
            raise ValueError(f"pathway_dim must be > 0, got {self.pathway_dim}")
        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {self.embed_dim}")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.attention_heads < 1:
            raise ValueError("attention_heads must be >= 1")
        # Heads must divide embed_dim for MultiheadAttention to accept the shape.
        if self.embed_dim % self.attention_heads != 0:
            raise ValueError(
                f"embed_dim {self.embed_dim} not divisible by attention_heads "
                f"{self.attention_heads}"
            )
        for ratio_name in ("embedding_mlp_hidden_ratio", "classifier_mlp_hidden_ratio"):
            ratio = getattr(self, ratio_name)
            if not (math.isfinite(ratio) and ratio > 0):
                raise ValueError(f"{ratio_name} must be finite and > 0, got {ratio}")


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate:              float
    weight_decay:               float
    grad_clip:                  float       # max grad norm; 0 disables
    lr_scheduler_factor:        float       # ReduceLROnPlateau factor
    lr_scheduler_patience:      int         # eval epochs before halving LR
    random_seed:                int
    validation_every_k_epochs:  int
    early_stopping_patience_m:  int
    max_epochs:                 int
    batch_size:                 int
    train_batches_per_epoch:    int         # 0 = auto (cover full train set per epoch)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0):
            raise ValueError("learning_rate must be finite and > 0")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay}")
        if not (math.isfinite(self.grad_clip) and self.grad_clip >= 0):
            raise ValueError(f"grad_clip must be finite and >= 0, got {self.grad_clip}")
        if not 0.0 < self.lr_scheduler_factor < 1.0:
            raise ValueError(
                f"lr_scheduler_factor must be in (0, 1), got {self.lr_scheduler_factor}"
            )
        if self.lr_scheduler_patience < 0:
            raise ValueError(
                f"lr_scheduler_patience must be >= 0, got {self.lr_scheduler_patience}"
            )
        if self.validation_every_k_epochs < 1:
            raise ValueError(
                f"validation_every_k_epochs must be >= 1, got {self.validation_every_k_epochs}"
            )
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be >= 1")
        if self.train_batches_per_epoch < 0:
            raise ValueError(
                f"train_batches_per_epoch must be >= 0, got {self.train_batches_per_epoch}"
            )
        # ⛔ EARLY STOPPING MUST OUTLAST THE LR SCHEDULE, OR THE SCHEDULE NEVER RUNS.
        # ReduceLROnPlateau needs `lr_scheduler_patience + 1` validations without
        # improvement before it halves anything, and a validation happens every
        # `validation_every_k_epochs` epochs; early stopping counts EPOCHS. Set it at or
        # below that product and every run dies at its first plateau having never
        # dropped the learning rate. That is not hypothetical: 17 of the first
        # campaign's 18 runs stopped that way, patience 20 against a first drop at 30.
        first_drop = (self.lr_scheduler_patience + 1) * self.validation_every_k_epochs
        if self.early_stopping_patience_m <= first_drop:
            raise ValueError(
                f"early_stopping_patience_m ({self.early_stopping_patience_m} epochs) "
                f"must exceed the {first_drop} epochs the LR scheduler needs before its "
                f"first halving (({self.lr_scheduler_patience} + 1) validations x "
                f"{self.validation_every_k_epochs} epochs), or training always stops "
                f"before the learning rate ever drops.")


@dataclass(frozen=True)
class HardNegativesConfig:
    """Hard-negative pool config. Note: there is no `feature_variant`
    knob — under per-variant hard-neg tables (see manuscript §8.3),
    each feature variant gets its own top-K table, so the active
    variant is fixed by `features.default_variant`."""
    k: int


@dataclass(frozen=True)
class FeaturesConfig:
    variants:         tuple[str, ...]
    default_variant:  str


@dataclass(frozen=True)
class Config:
    data:           DataConfig
    model:          ModelConfig
    training:       TrainingConfig
    hard_negatives: HardNegativesConfig
    features:       FeaturesConfig

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        # A misspelled key in the model: block used to be discarded in silence, which
        # is the same outcome as a switch being unread: you ask for an ablation and
        # train the baseline, and the checkpoint records the baseline.
        import dataclasses as _dc
        known = {f.name for f in _dc.fields(ModelConfig)}
        unknown = set(d.get("model", {})) - known
        if unknown:
            raise ValueError(
                f"unknown key(s) in the model: block of the config: {sorted(unknown)}. "
                f"Known keys: {sorted(known)}")
        return cls(
            data=DataConfig(**d["data"]),
            model=ModelConfig(
                embed_dim=int(d["model"]["embed_dim"]),
                n_layers=int(d["model"]["n_layers"]),
                attention_heads=int(d["model"]["attention_heads"]),
                dropout=float(d["model"]["dropout"]),
                embedding_mlp_hidden_ratio=float(d["model"].get("embedding_mlp_hidden_ratio", 1.0)),
                classifier_mlp_hidden_ratio=float(d["model"].get("classifier_mlp_hidden_ratio", 1.0)),
                embedding_hidden_dims=(tuple(d["model"]["embedding_hidden_dims"])
                                       if d["model"].get("embedding_hidden_dims") else None),
                # ⛔ EVERY ModelConfig FIELD MUST BE LISTED HERE. This block builds the
                # dataclass field by field, so a field added to ModelConfig and to
                # configs/model.yaml but NOT to this list is read and silently thrown
                # away: the YAML asks for an ablation and you train the baseline, and
                # the checkpoint records the default. That shipped once, on 2026-08-20.
                # `test_every_model_field_is_read_from_yaml` now fails if it recurs.
                use_self_attention=bool(d["model"].get("use_self_attention", True)),
                readout=str(d["model"].get("readout", "cross_attention")),
                use_abundance=bool(d["model"].get("use_abundance", True)),
                community_repr=str(d["model"].get("community_repr", "set")),
                gene_encoder=str(d["model"].get("gene_encoder", "dense")),
                use_complementarity=bool(d["model"].get("use_complementarity", False)),
                pathway_dim=int(d["model"].get("pathway_dim", 8)),
            ),
            training=TrainingConfig(
                learning_rate=float(d["training"]["learning_rate"]),
                weight_decay=float(d["training"]["weight_decay"]),
                grad_clip=float(d["training"]["grad_clip"]),
                lr_scheduler_factor=float(d["training"]["lr_scheduler_factor"]),
                lr_scheduler_patience=int(d["training"]["lr_scheduler_patience"]),
                random_seed=int(d["training"]["random_seed"]),
                validation_every_k_epochs=int(d["training"]["validation_every_k_epochs"]),
                early_stopping_patience_m=int(d["training"]["early_stopping_patience_m"]),
                max_epochs=int(d["training"]["max_epochs"]),
                batch_size=int(d["training"]["batch_size"]),
                train_batches_per_epoch=int(d["training"]["train_batches_per_epoch"]),
            ),
            hard_negatives=HardNegativesConfig(**d["hard_negatives"]),
            features=FeaturesConfig(
                variants=tuple(d["features"]["variants"]),
                default_variant=d["features"]["default_variant"],
            ),
        )


# ────────────────────────────────────────────────────────────────────────
# Default config path resolver + loader
# ────────────────────────────────────────────────────────────────────────

def config_dir() -> Path:
    """Wheels ship the YAML under core. A checkout keeps it at the project root."""
    package = Path(__file__).resolve().parent
    bundled = package / "configs"
    return bundled if bundled.is_dir() else package.parent / "configs"


def _default_config_path() -> Path:
    return config_dir() / "model.yaml"


@lru_cache(maxsize=4)
def load_config(path: Path | str | None = None) -> Config:
    """Load and validate the config. Cached per path."""
    p = Path(path) if path else _default_config_path()
    with p.open("r") as f:
        raw = yaml.safe_load(f)
    return Config.from_dict(raw)
