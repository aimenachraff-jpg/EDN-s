# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.1.1] - 2026-11-30

Documentation-only patch. PyPI's 1.1.0 long description still described semantic
evaluation as future work; this release syncs the published README with the repository.
No runtime behaviour changed.

### Changed

- Documentation refresh (2026-11-28): every Markdown file was re-audited after the
  1.1.0 release. Phase 0-3 status reports moved to `docs/archive/` with historical
  banners; live documents now describe the completed project (Phase 9, 266 tests,
  `edns` 1.1.1). The experiment tracker lists only executed runs, and the research
  plan/log record the actual completion dates.
- Version bumped to 1.1.1 in `pyproject.toml`, `edns.__version__`, `CITATION.cff` and the
  package version assertion test.

## [1.1.0] - 2026-11-28

Phase 7 (downstream/semantic hallucination) is complete and ships in the package, plus
the documentation and packaging pass that was pending since 1.0.2.

### Added

- Semantic hallucination evaluation on a frozen downstream task: `edns.hallucination`
  gains `semantic_drop` and `evaluate_predictions`, and a new `edns.downstream` module
  provides the `SmallCNN` classifier with `train_classifier`, `evaluate_classifier` and
  `predict_tensor`. All are re-exported from the top-level `edns` namespace.
- Phase 7 downstream results on EuroSAT-MS (4,139 test patches): HR 0.978, bicubic x4
  0.376 (61.5% relative drop, detected), EDSR-small 0.445 (54.5% relative drop,
  detected). Metrics in `results/metrics/phase7_eurosat.json`; summary table in
  `results/tables/phase7_eurosat_table.md`.
- Kaggle helpers: `scripts/kaggle_auth.py` (credential loading), `scripts/kaggle_push_kernel.py`
  (REST kernel push) and `scripts/kaggle_phase7_eurosat.py` (the self-contained notebook
  that produced the Phase 7 numbers).
- Documentation suite: installation, quick start, dataset, training, evaluation,
  architecture, API reference, reproducibility and limitations.
- `README.md` rewritten with verified metrics, the EDN-S / research distinction, and an
  explicit academic-status note.
- Repository visuals under `docs/assets/`: banner, results gallery (LR / bicubic / EDN-S /
  HR, plus detail crops), architecture and evaluation diagram, and metrics charts.
- Generation scripts: `scripts/make_banner.py`, `scripts/make_results_gallery.py`,
  `scripts/make_architecture_diagram.py`, `scripts/make_metrics_chart.py`.
- `CHANGELOG.md`, `CONTRIBUTING.md` and `CITATION.cff`.
- `docs/repository_audit.md` recording the verified repository state.

### Fixed

- Kaggle push scripts no longer embed an access token. Credentials are resolved from
  `KAGGLE_ACCESS_TOKEN`, `~/.kaggle/access_token` or `~/.kaggle/kaggle.json`, and the
  scripts derive paths from `__file__` instead of hard-coded user directories.
- Missing `Optional` and `Path` imports in `src/edns/utils/helpers.py`.
- `run_sr(compute_hallucination=True)` read a non-existent `any_hallucination` key and
  looked for categories at the wrong level of the `detect_all()` result. The report now
  uses `detect_all()["details"]` and `detected_types`, and the CLI summary prints the real
  per-category results.
- Normalisation statistics and the default model config are now resolved from the
  installed package before falling back to a source checkout, so a pip-installed CLI can
  start.
- `scripts/make_example_images.py` no longer contains a hard-coded absolute path.
- `setup.py` is a compatibility shim; metadata lives in `pyproject.toml`.

### Changed

- README, `AGENTS.md`, `PROJECT_UPDATE.md` and `docs/limitations.md` now record Phase 7
  as complete; semantic hallucination is no longer described as unevaluated. The thesis
  (24 pages) was rebuilt with the Phase 7 results in the conclusion.
- Version bumped to 1.1.0 across `pyproject.toml`, `edns.__version__`, `CITATION.cff`
  and the documentation.
- `pyproject.toml` description, keywords, authors, URLs, extras and package data updated.
- The invalid `gui = ["tkinter"]` extra was removed; `full` now means `edns[dev,cloud]`.
- LICENSE copyright holder updated to the canonical author name.
- `.gitignore` allows `docs/assets/` images to be tracked.

### Removed

- Throwaway Kaggle diagnostic and push helpers superseded by `scripts/kaggle_push_kernel.py`.

## [1.0.2] - 2026-11-19

### Added

- Hallucination detection in the CLI (`--hallucination`, `--hr`, `--report`) and in the
  Python API (`compute_hallucination`, `hr_reference_path`,
  `hallucination_report_path`).

### Changed

- Package URLs, description and keywords updated for the public repository.
- Version bumped to 1.0.2.

## [1.0.1] - 2026-11-19

### Fixed

- Author name and GitHub URLs corrected in package metadata.

## [1.0.0] - 2026-11-19

### Added

- Initial PyPI release of `edns`.
- EDSR-small model for four-band ×4 satellite super-resolution.
- Tiled inference with overlap blending and GeoTIFF output.
- Evaluation metrics: PSNR, MSE, MAE, SSIM, SAM, ERGAS, SCI, wavelet HH energy, GLCM
  entropy and TUS.
- Reference-based hallucination detection (spectral, structural, textural, semantic
  interface).
- `edns-sr` command-line interface.
