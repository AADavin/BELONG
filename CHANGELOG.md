# Changelog

This log tracks the BELONG software. The trained weights and reference catalogue
have their own [version history on Zenodo](https://doi.org/10.5281/zenodo.25827984).

## [0.3.1] · 2026-12-31

- Fix stale catalogue scores after NumPy edits and support tensors created in
  PyTorch inference mode. Unchanged contiguous arrays still reuse prepared rows.
- Prevent concurrent downloads from overwriting files without `--force`,
  including on filesystems without hard links. Retry interrupted transfers.
- Recognise numeric sample IDs in profile headers, report invalid catalogues
  more clearly and show the installed version with `belong --version`.
- Correct self-exclusion for single-member communities and handle empty
  catalogues. Reject the incompatible sparse encoder and mean-bag combination.
- In `core.eval.evaluate`, exclude the candidate from its own co-occurrence
  context. In `core.metrics`, handle ties independently of input order. These
  changes can affect comparisons with earlier evaluations. The masked-member
  Hit@1 and Hit@10 calculations in `core.masked_lm` are unchanged.

Thanks to [Francisco Zorrilla](https://github.com/franciscozorrilla) for
[#1](https://github.com/AADavin/BELONG/pull/1) and
[#2](https://github.com/AADavin/BELONG/pull/2).

[Software archive](https://doi.org/10.5281/zenodo.25840232)

## [0.3.0] · 2026-12-31

- `belong download` fetches and verifies the five gut model checkpoints and
  mOTUs v4.0 catalogue from Zenodo. Use `--fold` for one checkpoint,
  `--output-dir` for a different destination and `--force` to repair damaged files.
- `belong demo` and `belong score` default to fold 0 in `./weights/`.
  Explicit paths remain supported. Neither command contacts Zenodo.

[Software archive](https://doi.org/10.5281/zenodo.25830662)

## [0.2.0] · 2026-12-31

### Added

- Installable Python wheel with bundled model configuration and a `belong` command.
- `belong demo` for testing a trained checkpoint with synthetic inputs on a CPU.
- `belong score` for ranking a candidate against a single mOTUs v4.0 profile.
  The output includes the number of members, the fraction dropped for missing
  features and the unassigned fraction.
- A Python interface for converting profiles to communities, with checks for
  duplicate IDs, invalid abundances, insufficient members and catalogue mismatches.

### Changed

- Checkpoint loading now uses restricted PyTorch deserialization and supports
  the original training metadata. The minimum supported PyTorch version is 2.6.
- The model registry and YAML configuration work from both the installed wheel
  and a source checkout.

[Software archive](https://doi.org/10.5281/zenodo.25827875) ·
[Compatible weights and catalogue 1.0.0](https://doi.org/10.5281/zenodo.25827984)

## [0.1.0] · 2026-11-01

- First public archive of the model architecture, masked-member training,
  evaluation, baselines, Python scoring interface and offline tests.

[Software archive](https://doi.org/10.5281/zenodo.23857113)

[0.3.1]: https://github.com/AADavin/BELONG/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/AADavin/BELONG/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/AADavin/BELONG/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/AADavin/BELONG/tree/v0.1.0
