# Changelog

This log tracks the BELONG software. The trained weights and reference catalogue
have their own [version history on Zenodo](https://doi.org/10.5281/zenodo.25827984).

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

[0.3.0]: https://github.com/AADavin/BELONG/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/AADavin/BELONG/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/AADavin/BELONG/tree/v0.1.0
