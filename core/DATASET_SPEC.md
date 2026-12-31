# Legacy training dataset format

The counts and identifiers below describe an earlier training dataset.
For inference with belong-gut-p001, use the v4.0 catalogue and 11,063
features described in the project README. No training dataset is needed.

> ⚠️ This document specifies the **on-disk format** of a prepared dataset,
> `data/processed/<name>.pt`.
> The biological definitions (positives, negatives, gray zone, feature
> schema, hard-negative selection) live in the manuscript's Methods — that
> is the source of truth. This file documents only the dict structure
> that the dataset builder writes and `core/data.py` reads, so the two
> cannot drift.

## Output file

`data/processed/<name>.pt` — single `torch.save` of the dict described
below. Built fresh from the raw inputs, which are read-only and never
mutated.

## Top-level structure

```python
{
  'meta': {...},            # build provenance
  'samples': {...},         # per-sample arrays
  'gut_motus': {...},       # the positive pool P (per the manuscript's Methods)
  'non_gut_motus': {...},   # the labelled-negative pool N (per the manuscript's Methods)
  'features': {...},        # gene-cluster matrices (per the manuscript's Methods)
  'hard_negatives': {...},  # per-sample top-K mapping (per the manuscript's Methods)
  'splits': {...},          # 5-fold study-grouped CV (per the manuscript's Methods)
}
```

## `meta`

```python
{
  'built_at': str,                       # ISO timestamp
  'manuscript_anchor': 'Methods, dataset construction',
  'sha256': dict[str, str],              # filename → sha256 of every raw input
  'spec_version': str,                   # this file's git rev
}
```

## `samples` (67,196 gut metagenomes)

```python
{
  'sample_ids': list[str],                    # length 67,196
  'sample_stoi': dict[str, int],
  'study_labels': IntTensor [67,196],
  'study_stoi': dict[str, int],               # 218 studies
  'communities': list[tuple],                 # (motu_idx, abundance) per sample
                                              # motu_idx are GUT-pool indices
  'unassigned_fractions': FloatTensor [67,196],
  'l2_labels': IntTensor [67,196],
  'l4_labels': IntTensor [67,196],
}
```

## `gut_motus` (positive pool P)

```python
{
  'motu_ids': list[str],                      # length 19,013; format mOTUv4.1_xxxxxx
  'motu_stoi': dict[str, int],
  'motu_itos': dict[int, str],
  'prevalence': FloatTensor [19,013],
  'never_reach_threshold_motus': list[str],   # the gray-zone mOTUs (per the manuscript's Methods)
}
```

## `non_gut_motus` (labelled-negative pool N)

Definition: see the manuscript's Methods (operational β criterion).

```python
{
  'motu_ids': list[str],                      # length ~96K
  'motu_stoi': dict[str, int],
  'motu_itos': dict[int, str],
  'source_study': list[str],                  # diagnostic only; "" for reference genomes
  'env_l2': list[str],                        # diagnostic only; "" if unannotated
  'env_l4': list[str],                        # diagnostic only; "" if unannotated
}
```

`source_study` / `env_l2` / `env_l4` are **post-hoc metadata** (mBIOs
join), not used as filters. Reference-genome mOTUs (e.g. `RSGB23-*`)
have empty strings here because they have no environmental study.

## `features` (gene-cluster matrices)

Schema and application defined in the manuscript's Methods.

```python
{
  '1K':  FloatTensor [N_motus, 1,000],
  '5K':  FloatTensor [N_motus, 5,000],
  '10K': FloatTensor [N_motus, 10,000],       # default
  '20K': FloatTensor [N_motus, 20,000],
  'motu_index': dict[str, int],               # motu_id → row index
  'cluster_ids': {
    '1K':  list[str],
    '5K':  list[str],
    '10K': list[str],
    '20K': list[str],
  },
}
```

Row order: gut mOTUs first (in `gut_motus['motu_ids']` order),
then non-gut survivors (in `non_gut_motus['motu_ids']` order).
`N_motus = 19,013 + |non_gut_motus|`.

## `hard_negatives` (offline-condensed top-K mapping)

Pipeline defined in the manuscript's Methods.
**β semantic + per-variant:** the top-K table is keyed by **gut mOTU
index**, and a separate table is computed for each feature variant.
Each gut mOTU has its own list of K most-similar non-gut mOTUs in each
variant's feature space.

```python
{
  'k': 10,                                          # top-K per gut mOTU
  'per_variant': {
    '1K':  {'topk_motu_ids': IntTensor [19,013, 10],
            'cosine_scores': FloatTensor [19,013, 10]},
    '5K':  {'topk_motu_ids': IntTensor [19,013, 10],
            'cosine_scores': FloatTensor [19,013, 10]},
    '10K': {'topk_motu_ids': IntTensor [19,013, 10],
            'cosine_scores': FloatTensor [19,013, 10]},
    '20K': {'topk_motu_ids': IntTensor [19,013, 10],
            'cosine_scores': FloatTensor [19,013, 10]},
  },
  'computed_at': str,                               # ISO timestamp
  'source_pool_size': int,                          # |N| at build time
}
```

Indices in every variant's `topk_motu_ids` point into the **condensed**
`non_gut_motus` pool (which is the *union* of survivors across all
variants — empirically about 32k mOTUs out of the 90k source N-pool),
so training-time sampling is a single tensor lookup once
the active variant is known. Row order matches `gut_motus['motu_ids']`
(gut-pool index = row index).

## `splits` (5-fold study-grouped CV)

```python
{
  'folds': list[dict],                        # length 5
                                              # each: {'train_studies': [...], 'val_studies': [...]}
  'fold_assignment': IntTensor [67,196],      # 0..4 per sample
  'sha': str,                                 # sha256 of the dataset payload
}
```

## Phylogeny (deferred)

Not part of this artefact. Distances are computed on demand from the
Newick tree at `data/raw/fasttree_bacteria.nwk` via ete3 / dendropy.

## Provenance / reproducibility

The dataset builder records SHA-256 of every raw input it
consumes plus the mOTU catalogue version (v4.1) and writes the dataset
SHA into `meta['sha256']`. SHA mismatch at training-loop startup fails
loud rather than training on a dataset that is not the one recorded.
