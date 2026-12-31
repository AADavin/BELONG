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

Run `belong download --fold 0` to create the `weights` folder, then run
this example in the same directory. It uses the same synthetic inputs as `belong demo`.

```python
from core.adapter import load_adapter
from core.cli import demo_inputs, score

adapter = load_adapter("weights/belong-gut-p001_fold0_best.pt",
                       feature_variant="20K", device="cpu")
result = score(adapter, *demo_inputs())
print(result["score"])  # approximately -1.81508
```

For a real sample, use the matching reference catalogue and supply a
candidate ID in the CANDIDATE environment variable.

```python
import os
from core.cli import load_catalogue
from core.profiles import read_profile

features, index = load_catalogue("weights/catalogue.npz")
result = score(adapter, features, index, read_profile("sample.tsv"),
               os.environ["CANDIDATE"])
print(result)
```

The optional `load_model("belong-gut-p001", fold=0)` registry uses the
directory layout in `configs/models.yaml`, relative to the source tree or,
for an installed wheel, the current directory. The explicit path above
works with the flat checkpoint distribution.

## Class names

`Config`, `Paths`, `CommunityDataset`, `MaskedLMAdapter` — plain and unprefixed.
`core/adapter/__init__.py` is the shortest statement of the public surface.

## Add a new model family

Write one file `core/adapter/<name>.py`: subclass `ModelAdapter`, implement the three
`score_*` methods + `from_checkpoint`, write a `detector(checkpoint) -> bool`, and call
`register_adapter(detector, YourAdapter)`. No edits to existing files.

Features must be **binary {0,1}** — continuous feature values are unsupported.

`tests/` covers the contract for the adapter shipped here. A new adapter family should
be held to the same tests before anything downstream relies on it.
