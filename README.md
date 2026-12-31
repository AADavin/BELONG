<p align="center">
  <img src="https://raw.githubusercontent.com/AADavin/BELONG/main/assets/belong.png" width="400" alt="BELONG">
</p>

<p align="center">
  <a href="https://github.com/AADavin/BELONG/releases/latest"><img alt="Latest software release" src="https://img.shields.io/github/v/release/AADavin/BELONG?label=release&amp;color=08747D"></a>
  <a href="https://github.com/AADavin/BELONG/actions/workflows/tests.yml"><img alt="Tests on main" src="https://github.com/AADavin/BELONG/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/AADavin/BELONG/blob/main/pyproject.toml"><img alt="Python 3.10 or later" src="https://img.shields.io/badge/python-3.10%2B-08747D"></a>
  <a href="https://github.com/AADavin/BELONG/blob/main/LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/license-MIT-08747D"></a>
</p>
<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25830662"><img alt="Software DOI 10.5281/zenodo.25830662" src="https://img.shields.io/badge/software_DOI-10.5281%2Fzenodo.25830662-08747D"></a>
  <a href="https://doi.org/10.5281/zenodo.25827984"><img alt="Model DOI 10.5281/zenodo.25827984" src="https://img.shields.io/badge/model_DOI-10.5281%2Fzenodo.25827984-D65B36"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#score-a-profile">Score a profile</a> ·
  <a href="https://github.com/AADavin/BELONG/blob/main/core/adapter/README.md">Python API</a> ·
  <a href="#citation-and-credits">Cite BELONG</a> ·
  <a href="https://github.com/AADavin/BELONG/blob/main/CHANGELOG.md">Changelog</a>
</p>

BELONG ranks candidate organisms by how well their gene content fits a
microbial community. It uses the gene families present in each organism
and the relative abundances of community members. During training, BELONG
learns to recover one of two hidden members from a set of candidates.

| Human gut communities | Studies | Organisms | KEGG orthologues |
| ---: | ---: | ---: | ---: |
| 66,428 | 215 | 16,238 | 11,063 |

## Quick start

Install [BELONG from PyPI](https://pypi.org/project/belong/)
and download the [trained model and catalogue](https://doi.org/10.5281/zenodo.25827984).
If you already have verified files in `./weights/`, the downloader reuses them.

In an empty directory on macOS or Linux, run the following with Python 3.10
or later. The demo runs on a CPU and needs no sample data.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install belong
belong download
belong demo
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

### Download options

`belong download` saves the five checkpoints and reference catalogue from
[Zenodo model release 1.0.0](https://doi.org/10.5281/zenodo.25827984) to
`./weights/` (about 80 MB). It checks SHA-256 hashes before installing each
file. Repeating the command skips verified files. After an interruption,
rerun the same command to fetch any missing files.

| Command | Use |
| --- | --- |
| `belong download --fold 0` | Just the demo checkpoint and catalogue (about 23 MB). Folds 0–4 are available. |
| `belong download --output-dir /path/to/models` | Store the files in another directory. |
| `belong download --force` | Replace mismatched files only after the new copies pass verification. |
| `belong download --help` | Show all options. |

The demo and profile commands use fold 0 in `./weights/` by default.
For a different fold or directory, specify the checkpoint path explicitly.
For example, to run fold 3 with files in `models/`, use the following.

```sh
belong download --fold 3 --output-dir models
belong demo --weights models/belong-gut-p001_fold3_best.pt
```

## Score a profile

Use a single **mOTUs v4.0** sample and the matching **belong-gut-p001**
reference catalogue. The catalogue maps organism IDs to gene families.
BELONG checks its contents and ordering before scoring.

After downloading the files, you can run `belong demo` and `belong score`
offline. Profiles stay on your computer.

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
belong score --profile sample.tsv --candidate "${CANDIDATE:?Set CANDIDATE first}"
```

Use `--weights` and `--catalogue` to supply explicit file paths if you chose
another directory or checkpoint.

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
compatibility. See [the Python interface](https://github.com/AADavin/BELONG/blob/main/core/adapter/README.md).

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

The source includes the [architecture](https://github.com/AADavin/BELONG/blob/main/core/model.py), [training](https://github.com/AADavin/BELONG/blob/main/core/train.py),
[evaluation](https://github.com/AADavin/BELONG/blob/main/core/eval.py), [baselines](https://github.com/AADavin/BELONG/blob/main/core/baselines.py) and [configuration](https://github.com/AADavin/BELONG/blob/main/configs/model.yaml).
Dataset-dependent tests and retraining require separately prepared data.
The [legacy dataset specification](https://github.com/AADavin/BELONG/blob/main/core/DATASET_SPEC.md) describes an earlier
training format. Use the catalogue described above for inference.

## Citation and credits

Use [CITATION.cff](https://github.com/AADavin/BELONG/blob/main/CITATION.cff) to cite the software. If you use the trained
model, please also cite the weights and catalogue.

| Release | DOI | Licence |
| --- | --- | --- |
| BELONG software 0.3.0 | [10.5281/zenodo.25830662](https://doi.org/10.5281/zenodo.25830662) | [MIT](https://github.com/AADavin/BELONG/blob/main/LICENSE) |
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

<div align="center">
  <table align="center">
    <tr>
      <td align="center">
        <strong>Gene content predicts membership compatibility within gut microbiomes</strong><br>
        Adrián A. Davín<sup>*</sup>, Francisco Zorrilla<sup>*</sup>, Lukas Malfertheiner<sup>*</sup>,<br>
        Janko Tackmann, Matteo Peluso, Christian von Mering and Shinichi Sunagawa<br>
        <em>Manuscript in preparation</em><br>
        <sub>* These authors contributed equally.</sub>
      </td>
    </tr>
  </table>
</div>
