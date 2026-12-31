<p align="center">
  <img src="assets/belong.png" width="430" alt="BELONG">
</p>

<p align="center">
  <strong>Which organisms fit a microbial community?</strong><br>
  <a href="https://doi.org/10.5281/zenodo.25827875">Software 0.2.0</a> ·
  <a href="https://doi.org/10.5281/zenodo.25827984">Weights and catalogue 1.0.0</a> ·
  <a href="core/adapter/README.md">Python API</a>
</p>

BELONG ranks candidate organisms using their gene content and the gene
content and relative abundances of the community’s members. During training,
the model sees a community with two members hidden and learns to identify
one of them among alternative candidates.

The human gut model was trained across **66,428 communities from 215 studies**.
Its reference catalogue covers **16,238 organisms** profiled with mOTUs v4.0.

## Quick start

Run the following commands in an empty directory on macOS or Linux with
Python 3.12, `curl` and `shasum`. The example uses the published CPU-compatible
wheel and one trained checkpoint. No sample data or GPU is required.

### 1. Install BELONG

```sh
python3 -m venv .venv
source .venv/bin/activate
curl -fL --retry 4 -o belong-0.2.0-py3-none-any.whl \
  'https://zenodo.org/records/25827875/files/belong-0.2.0-py3-none-any.whl?download=1'
echo 'e7fc15c46a8a1e38a00b0d104844f33d8dce51619a61abaa3a5a8782bdcbe36d  belong-0.2.0-py3-none-any.whl' | shasum -a 256 -c - &&
  python -m pip install ./belong-0.2.0-py3-none-any.whl
```

Alternatively, clone [this repository](https://github.com/AADavin/BELONG)
and run `python -m pip install .` from its root in an activated virtual environment.

### 2. Try a trained checkpoint

```sh
mkdir -p weights
curl -fL --retry 4 -o weights/belong-gut-p001_fold0_best.pt \
  'https://zenodo.org/records/25827984/files/belong-gut-p001_fold0_best.pt?download=1'
echo 'ac6aff99f3a8ebabaf20c3743714ca667e78e42d18abb9d69bd46730eb749cc5  weights/belong-gut-p001_fold0_best.pt' | shasum -a 256 -c - &&
  belong demo --weights weights/belong-gut-p001_fold0_best.pt
```

Expect `"synthetic": true`, `"members": 12` and a score near **−1.81508**.
This example scores one synthetic candidate against 12 synthetic members.
Compare scores for different candidates in the same community using the same
checkpoint. A higher logit indicates a better fit. Scores do not establish
causal interactions or estimate the probability of colonisation.

### 3. Download the reference catalogue

For a real profile, download the matching organism and gene family table.

```sh
curl -fL --retry 4 -o weights/catalogue.npz \
  'https://zenodo.org/records/25827984/files/catalogue.npz?download=1'
echo '57cccf832ece0981bb658acc8f60545d97bd60697203483e59b875428f403b97  weights/catalogue.npz' | shasum -a 256 -c -
```

Check that each file reports `OK` before using it. You can also download the
[full model release](https://doi.org/10.5281/zenodo.25827984) into `weights/`
and verify all five folds and supporting files with
`(cd weights && shasum -a 256 -c SHA256SUMS)`.

## Score one candidate in a profile

You need the exact **belong-gut-p001** reference catalogue and a single
sample profiled with **mOTUs v4.0**. The weights alone cannot map organism
IDs to gene content. The CLI checks the catalogue contents and ordering.

1. Prepare a two-column TSV with the optional header `motu_id` and `count`.
   Use one bare mOTU ID per row and a finite, non-negative count or abundance.
   Keep all rows on the same scale and retain `mOTUv4.0_unassigned` when
   available. Lines beginning with `#` are skipped. Duplicate IDs and extra
   sample columns are rejected.
2. Choose a candidate ID in the catalogue that is absent or below the
   membership threshold in this sample. Set `CANDIDATE` to that ID.
3. Run the command with your local paths.

```sh
belong score --weights weights/belong-gut-p001_fold0_best.pt \
  --catalogue weights/catalogue.npz --profile sample.tsv --candidate "${CANDIDATE:?Set CANDIDATE first}"
```

Membership starts at 0.1% of the **whole sample**, including unassigned
reads. At least ten members must have catalogue rows. Member abundances
retain their whole-sample scale. Check `dropped_abundance`, the fraction
of the sample above threshold without catalogue rows. A large value means
the model sees a partial community. The reported `unassigned_fraction`
includes this dropped fraction, below-threshold rows and the unassigned bin.

The catalogue is a NumPy archive containing ordered Unicode arrays
`motu_ids` (16,238) and `ko_ids` (11,063) and a binary `uint8` matrix
`features` (16,238 × 11,063). The historical feature name `20K` refers to
these 11,063 KEGG orthologues. Equal dimensions alone do not establish
compatibility. See [the Python interface](core/adapter/README.md).

## Choose a checkpoint

The five checkpoints correspond to study-grouped folds across 66,428 gut
communities from 215 studies. For internal validation, use the fold that
held out the sample's study. Organisms can occur in more than one fold.
For an independent study, choose and report the fold in advance and use
the same weights when comparing candidates. Fold 0 is the example here.
The five models are separate fits. No full-cohort fit is included.

## Development

From the repository root, run the offline suite without model files or training data.

```sh
python -m pip install '.[test]'
python -m pytest -q -m 'not needs_data'
```

The source includes the [architecture](core/model.py), [training](core/train.py),
[evaluation](core/eval.py), [baselines](core/baselines.py) and [configuration](configs/model.yaml).
Dataset-dependent tests and retraining require separately prepared data.
The [legacy dataset specification](core/DATASET_SPEC.md) describes an earlier
training format. Use the catalogue described above for inference.

## Citation and credits

Please cite both releases when using the trained model.

| Release | DOI | Licence |
| --- | --- | --- |
| BELONG software 0.2.0 | [10.5281/zenodo.25827875](https://doi.org/10.5281/zenodo.25827875) | [MIT](LICENSE) |
| Trained weights and catalogue 1.0.0 | [10.5281/zenodo.25827984](https://doi.org/10.5281/zenodo.25827984) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

**Release authors** · Adrian Arellano Davin, Francisco Zorrilla and Lukas Malfertheiner

The catalogue adapts representative genome annotations from the
[mOTUs-db team](https://motus-db.org/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We selected gut organisms, converted annotations to binary gene family
presence and ordered the features to match the trained model.

---

<p align="center">
  <a href="https://sunagawalab.ethz.ch/"><strong>Sunagawa Lab</strong> · ETH Zürich</a>
  &nbsp; · &nbsp;
  <a href="https://nccr-microbiomes.ch/"><strong>NCCR Microbiomes</strong></a>
</p>
