# `core.adapter` — the stable model interface

The **plug-and-play layer**: one `ModelAdapter` contract so every experiment scores the model
without knowing the architecture or training regime underneath. Swap the checkpoint, the
experiments don't change.

This is the **only** supported way to query the model. Never import `core.model` directly in
an experiment.

| File | What it does |
|---|---|
| `base.py` | The abstract `ModelAdapter` contract + the `Community` dataclass (`member_features [K,D]`, `member_abundances [K]`, `unassigned_fraction`) + the `as_1d_f32` helper. Defines `score_candidate` / `score_candidate_batch` / `score_all` and the `feature_dim` / `family` / `is_deterministic` properties. |
| `mlm_adapter.py` | `MaskedLMAdapter` — wraps a trained masked-LM checkpoint. `from_checkpoint(path, feature_variant=…)` rebuilds the exact architecture from the checkpoint's own saved `model_config` (via `core.model.build_model_from_arch`), recovers `in_dim` from the weights, and scores faithfully to `core/train.py`: candidate placeholder log-abundance, members' real log-abundance, constant `x_global`, mask-based self-exclusion, one `sigmoid`. |
| `registry.py` | `load_model(name=None, fold=None)` + `list_models()` — resolve a model by **name** from `configs/models.yaml`. This is the entry point experiments should use. |
| `loader.py` | `load_adapter(path, …)` + `register_adapter(detector, cls)` — auto-detects the checkpoint family and returns the right adapter. Add a new model family here without touching callers. Also `describe_checkpoint(path)` — what a checkpoint says about itself (architecture, data settings, dataset read, fold, seed, build) without constructing the model, so a set of runs goes in one table. |
| `__init__.py` | Public exports: `ModelAdapter`, `Community`, `MaskedLMAdapter`, `load_adapter`, `load_model`, `list_models`, `register_adapter`, `registered_adapters`, `describe_checkpoint`, `AdapterError`, `CheckpointDetectionError`. |

## Use it

Load by **name**, not by path — the registry absorbs retrains and re-pointing:

```python
from core.adapter import load_model, list_models, Community

adapter = load_model()               # the registry default (fold 0)
adapter = load_model(fold=3)         # fold-matched: the fold that held out your study
list_models()                        # what's registered + which .pt are synced

scores = adapter.score_all(catalogue_features, community,
                           member_catalogue_indices=member_rows)
```

`load_adapter("<path>.pt", feature_variant="20K")` still exists for a raw checkpoint path
(one-off checkpoints, debugging), but anything committed should go through `load_model`.

The weights are not in git. Put a checkpoint where `configs/models.yaml` says, or point
that entry at wherever you keep it.

## Class names

`Config`, `Paths`, `CommunityDataset`, `MaskedLMAdapter` — plain and unprefixed.
`core/adapter/__init__.py` is the shortest statement of the public surface.

## Add a new model family

Write one file `core/adapter/<name>.py`: subclass `ModelAdapter`, implement the three
`score_*` methods + `from_checkpoint`, write a `detector(checkpoint) -> bool`, and call
`register_adapter(detector, YourAdapter)`. No edits to existing files.

Features must be **binary {0,1}** — a trained model fed continuous values NaNs.

`tests/` covers the contract for the adapter shipped here. A new adapter family should
be held to the same tests before anything downstream relies on it.
