<p align="center">
  <img src="assets/belong.png" width="400" alt="BELONG">
</p>

<p align="center"><strong>Which organisms fit a microbial community?</strong></p>

<p align="center">
  <a href="https://github.com/AADavin/BELONG/releases/latest"><img alt="Latest software release" src="https://img.shields.io/github/v/release/AADavin/BELONG?label=release&amp;color=08747D"></a>
  <a href="https://github.com/AADavin/BELONG/actions/workflows/tests.yml"><img alt="Tests on main" src="https://github.com/AADavin/BELONG/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <a href="pyproject.toml"><img alt="Python 3.10 or later" src="https://img.shields.io/badge/python-3.10%2B-08747D"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/license-MIT-08747D"></a>
</p>
<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25827875"><img alt="Software DOI 10.5281/zenodo.25827875" src="https://img.shields.io/badge/software_DOI-10.5281%2Fzenodo.25827875-08747D"></a>
  <a href="https://doi.org/10.5281/zenodo.25827984"><img alt="Model DOI 10.5281/zenodo.25827984" src="https://img.shields.io/badge/model_DOI-10.5281%2Fzenodo.25827984-D65B36"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#score-a-profile">Score a profile</a> ·
  <a href="core/adapter/README.md">Python API</a> ·
  <a href="#citation-and-credits">Cite BELONG</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

BELONG ranks candidate organisms by how well their gene content fits a
microbial community. It uses the gene families present in each organism
and the relative abundances of community members. During training, BELONG
learns to recover one of two hidden members from a set of candidates.

| Human gut communities | Studies | Organisms | KEGG orthologues |
| ---: | ---: | ---: | ---: |
| 66,428 | 215 | 16,238 | 11,063 |

## Quick start

Try a trained model on a CPU with synthetic inputs. You need Python 3.10 or
later, `curl` and `shasum`. Run these commands in an empty directory on
macOS or Linux. Keep the virtual environment active for the rest of the guide.

### 1. Install the published wheel

```sh
python3 -m venv .venv
source .venv/bin/activate
curl -fL --retry 4 -o belong-0.2.0-py3-none-any.whl \
  'https://zenodo.org/records/25827875/files/belong-0.2.0-py3-none-any.whl?download=1'
echo 'e7fc15c46a8a1e38a00b0d104844f33d8dce51619a61abaa3a5a8782bdcbe36d  belong-0.2.0-py3-none-any.whl' | shasum -a 256 -c - &&
  python -m pip install ./belong-0.2.0-py3-none-any.whl
```

For a source installation, see [Development](#development).

### 2. Try a trained checkpoint

```sh
mkdir -p weights
curl -fL --retry 4 -o weights/belong-gut-p001_fold0_best.pt \
  'https://zenodo.org/records/25827984/files/belong-gut-p001_fold0_best.pt?download=1'
echo 'ac6aff99f3a8ebabaf20c3743714ca667e78e42d18abb9d69bd46730eb749cc5  weights/belong-gut-p001_fold0_best.pt' | shasum -a 256 -c - &&
  belong demo --weights weights/belong-gut-p001_fold0_best.pt
```

The demo scores one synthetic candidate against 12 synthetic members.
With fold 0, the result should look like this. The last few digits can vary.

```json
{
  "score": -1.81508,
  "members": 12,
  "dropped_abundance": 0.0,
  "unassigned_fraction": 0.0,
  "synthetic": true
}
```

## Score a profile

Use a single **mOTUs v4.0** sample and the matching **belong-gut-p001**
reference catalogue. The catalogue maps organism IDs to gene families.
BELONG checks its contents and ordering before scoring.

### Download the reference catalogue

```sh
curl -fL --retry 4 -o weights/catalogue.npz \
  'https://zenodo.org/records/25827984/files/catalogue.npz?download=1'
echo '57cccf832ece0981bb658acc8f60545d97bd60697203483e59b875428f403b97  weights/catalogue.npz' | shasum -a 256 -c -
```

Check that each file reports `OK` before using it. You can also download the
[full model release](https://doi.org/10.5281/zenodo.25827984) into `weights/`
and verify all five folds and supporting files with
`(cd weights && shasum -a 256 -c SHA256SUMS)`.

### Prepare your sample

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

### Interpret the result

Compare candidates in the same community using the same checkpoint.
A higher score indicates a better fit. The logit does not measure the
probability of colonisation or establish a causal interaction.

| Output | Meaning |
| --- | --- |
| `score` | Raw model logit for the candidate. |
| `members` | Organisms with catalogue rows at or above 0.1% of the whole sample, including unassigned reads in the denominator. At least ten are required. |
| `dropped_abundance` | Fraction of the sample at or above the threshold with no catalogue row. Large values mean BELONG sees only part of the community. |
| `unassigned_fraction` | Fraction outside the retained members, including the unassigned bin, below-threshold rows and dropped abundance. |
| `synthetic` | `true` for the demo and `false` for a supplied profile. |

<details>
<summary>Reference catalogue format</summary>

The catalogue is a NumPy archive containing ordered Unicode arrays
`motu_ids` (16,238) and `ko_ids` (11,063) and a binary `uint8` matrix
`features` (16,238 × 11,063). The historical feature name `20K` refers to
these 11,063 KEGG orthologues. Equal dimensions alone do not establish
compatibility. See [the Python interface](core/adapter/README.md).

</details>

## Choose a checkpoint

The five checkpoints correspond to study-grouped folds across 66,428 gut
communities from 215 studies. For internal validation, use the fold that
held out the sample's study. Organisms can occur in more than one fold.
For an independent study, choose and report the fold in advance and use
the same weights when comparing candidates. Fold 0 is the example here.
The five models are separate fits. No full-cohort fit is included.

## Development

Clone the repository and activate a virtual environment. From the repository
root, install the test dependencies and run the offline suite. It requires
no model files or training data.

```sh
python -m pip install -e '.[test]'
python -m pytest -q -m 'not needs_data'
```

The source includes the [architecture](core/model.py), [training](core/train.py),
[evaluation](core/eval.py), [baselines](core/baselines.py) and [configuration](configs/model.yaml).
Dataset-dependent tests and retraining require separately prepared data.
The [legacy dataset specification](core/DATASET_SPEC.md) describes an earlier
training format. Use the catalogue described above for inference.

## Citation and credits

Use [CITATION.cff](CITATION.cff) to cite the software. If you use the trained
model, please also cite the weights and catalogue.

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
