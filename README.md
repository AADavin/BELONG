# BELONG

BELONG scores whether an organism belongs in a microbial community. It reads the organism's
**gene content** — which KEGG orthologue families its genome carries — and the gene content of
the community's current members, and returns a membership score.

Reading gene content rather than co-occurrence is what makes the model usable on organisms it
never saw in training: an organism with no co-occurrence history still has genes.

The architecture is permutation-invariant over community members. Members are embedded, mixed by
self-attention, pooled by cross-attention against the candidate, and scored. A community is a
set, so the score does not depend on the order its members arrive in — there is a test for that.
The model is trained as a masked language model over communities: hide a member, ask which
organism belongs there.

This repository holds the model, the training and evaluation code, and the query interface.
Trained weights and datasets are not in it.

## Install

```bash
pip install -r requirements.txt     # torch, numpy, pyyaml, pytest
```

## Run it without any data

The architecture builds and scores with random weights, so you can see its shape before you have
weights or a dataset:

```python
import torch
from core.config import load_config
from core.model import build_model

n_families = 11_063
in_dim = n_families + 1                      # gene families + the log-abundance slot

model = build_model(in_dim, load_config()).eval()

members    = (torch.rand(1, 12, in_dim) < 0.3).float()   # a community of 12 members
candidate  = (torch.rand(1, in_dim) < 0.3).float()       # the organism being scored
unassigned = torch.zeros(1, 1)                           # log of the unassigned fraction

with torch.no_grad():
    score = torch.sigmoid(model(members, candidate, unassigned))

print(f"belongs: {score.item():.3f}")        # 3,558,657 parameters at these settings
```

Hyperparameters come from [`configs/model.yaml`](configs/model.yaml). Nothing in `core/` hardcodes
one.

## With trained weights

Weights are referenced by name through [`configs/models.yaml`](configs/models.yaml), so moving
every caller onto a new checkpoint is one line in that file:

```python
from core.adapter import load_model

adapter = load_model()                              # the registry's default
adapter = load_model("belong-gut-p001", fold=3)     # a specific fold
```

The default is **`belong-gut-p001`**: 11,063 KEGG orthologue families, trained on a gut cohort of
66,428 communities and 16,238 organisms, in five study-grouped cross-validation folds.

**Score an organism with the fold that held out its study.** Any other fold saw that organism in
training, and the score is then meaningless. Each checkpoint carries its own architecture,
validation metrics and data configuration, so it can say what it is without you having to
remember.

`core.adapter` is the whole query interface. It is deliberately small —
[`core/adapter/README.md`](core/adapter/README.md) is its guide, and a new model family plugs in
behind the same contract without touching anything that already works.

## Layout

```
core/               the library
  model.py            architecture
  train.py            training loop
  eval.py             evaluation
  masked_lm.py        the masked-member objective
  data.py             dataset loading and per-batch operations
  baselines.py        non-neural baselines: prevalence, four co-occurrence variants
  metrics.py          ranking and classification metrics
  features/           feature construction from KEGG annotations
  adapter/            the query interface
  DATASET_SPEC.md     the dataset format the code expects
configs/model.yaml    hyperparameters
configs/models.yaml   the checkpoint registry
tests/                the offline suite
```

## Tests

```bash
make test       # 206 tests; no weights, no dataset, no cluster
make syntax     # compile-check
```

The suite runs on a laptop with nothing fetched. That is on purpose: the architecture, the
objective, the metrics and the adapter contract are all testable without data, and a test that
needs a 3 GB download does not get run.

## Licence

MIT — see [LICENSE](LICENSE).
