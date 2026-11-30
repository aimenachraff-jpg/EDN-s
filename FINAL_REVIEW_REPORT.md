# EDN-S — Final Review Report (Phase 9 documentation & validation pass)

**Status:** All work complete. This report describes the pre-release snapshot at
`1503c71 "beta update"`.

> **Post-release addendum (2026-11-28).** The authorization constraint was lifted and
> everything described here was published: `edns` 1.1.0 on PyPI, tag `v1.1.0` and a
> GitHub release, repository description/homepage/topics set, and `master` deleted.
> The report body is kept as the pre-release record. A documentation-only patch,
> `edns` 1.1.1, followed on 2026-11-30 to sync the PyPI long description with the
> refreshed README; tag `v1.1.1` and a GitHub release were created for it.

---

## 1. Scope preserved — nothing behavioral changed

| Area | Preserved? | Evidence |
|---|---|---|
| Model architecture | ✅ | `src/edns/models/edsr.py`: EDSR-small, 16 resblocks, 64 feats, ×4 PixelShuffle, 4 ch |
| Parameter count | ✅ | 1,518,764 (~1.52 M) — `import edns; EDSR()` verified |
| I/O shape | ✅ | `[1,4,64,64] → [1,4,256,256]` verified |
| Training methodology | ✅ | 300 epochs, L1, AdamW 1e-4, cosine, fp16 AMP, seed 42 — unchanged |
| Reported results | ✅ | All metrics still sourced from `results/metrics/*.json` (untouched) |
| Two code trees | ✅ | `src/edns/` (package) vs research tree — documented, not refactored |

Only narrow, non-behavioral defects were fixed (see §4). No model, training, or reported-result code was altered.

---

## 2. Visual assets (all in `docs/assets/`)

| Asset | Source | Status |
|---|---|---|
| `banner.png` (1600×440) | `scripts/make_banner.py` from real HR crop + navy overlay | ✅ generated & verified |
| `results_gallery.png` | LR / bicubic / EDN-S / HR + 200×200 detail row | ✅ generated from `results/figures/01–04` |
| `architecture.png` | EDSR pipeline + reference-based evaluation diagram | ✅ generated via matplotlib |
| `metrics.png` | Quality + hallucination bar charts from `results/metrics/*.json` | ✅ generated |

All four scripts committed (`scripts/make_*.py`). The gallery detail crop avoids clouds/empty borders via an integral-image energy scan.

---

## 3. Documentation suite

| File | Location | Content |
|---|---|---|
| README.md | root | Rewritten — 23 sections + EDN-S-vs-research section; verified metrics; academic-status clarification; no ASAL claim; no real-ALSAT-2B claims |
| docs/installation.md | docs/ | PyPI + source + dev install, requirements, verify, weights resolution order, troubleshooting |
| docs/quickstart.md | docs/ | CLI + Python API + hallucination + metrics API walkthrough |
| docs/dataset.md | docs/ | Sentinel-2 stand-in, bands, splits (7,968/2,712/4,068), tiling, normalisation, degradation |
| docs/training.md | docs/ | Config table, minimal loop, Kaggle template, checkpoints, `weights_only=False` note |
| docs/evaluation.md | docs/ | Metric suite + interpretation, hallucination thresholds/usage, annotation protocol, repro commands |
| docs/architecture.md | docs/ | Two-tree layout, module API, data-flow diagrams, design decisions, extension points |
| docs/api.md | docs/ | Full public API reference (package root, models, inference, data, evaluation, hallucination, utils) |
| docs/reproducibility.md | docs/ | Rewritten — environment, determinism, data provenance, degradation, training config, eval protocol, commands, limits |
| docs/limitations.md | docs/ | Data/model/evaluation/software/scope limits; what results do and don't support |
| CHANGELOG.md | root | Unreleased + 1.1.0/1.0.2/1.0.1/1.0.0 entries |
| CONTRIBUTING.md | root | Setup, tests, style, layout, data/checkpoint rules, PR checklist, scope |
| CITATION.cff | root | cff-version 1.2.0, author, version 1.1.0, MIT, repo/PyPI URLs |

---

## 4. Source fixes applied (narrow, non-behavioral)

| File | Fix |
|---|---|
| `src/edns/inference/app.py` | `run_sr(compute_hallucination=True)` read a non-existent `any_hallucination` key and looked for categories at the wrong level. Now uses `detect_all()["details"]` and `detected_types`; CLI summary prints real per-category results. Console emojis replaced with ASCII (Windows cp1252 crash). |
| `src/edns/evaluation/metrics.py` | `compute_all_metrics` docstring/args order corrected (SR first, HR second). TUS keys noted as diagnostic placeholders (HR-vs-HR PSNR is infinite). |
| `src/edns/inference/app.py` | Normalisation stats and default model config resolved from installed package before source-checkout fallback (pip-installed CLI works). |
| `scripts/make_example_images.py` | Hard-coded absolute path removed (previously done). |
| `pyproject.toml` | `Documentation` URL → `.../tree/main/docs`; version/keywords/authors/URLs/extras/package-data now at 1.1.0. |
| `setup.py` | Compatibility shim; metadata in `pyproject.toml`. |
| `.gitignore` | Allows `docs/assets/` images to be tracked. |

---

## 5. Validation results

| Check | Command | Result |
|---|---|---|
| Python syntax | `python -m compileall -q src scripts tests` | ✅ OK |
| Unit tests | `python -m pytest tests/ -q` | ✅ **246 passed in 26.97 s** |
| Package version | `import edns; edns.__version__` | ✅ **1.1.0** |
| Model params/shape | `EDSR()` on `[1,4,64,64]` | ✅ **1,518,764 params → `[1,4,256,256]`** |
| Editable install | `pip install -e . --no-deps` | ✅ metadata version 1.1.0 |
| Wheel build | `pip wheel . --no-deps` | ✅ `edns-1.1.0-py3-none-any.whl`; includes `edns/configs/models/edsr_small.yaml`, `edns/data/normalization_stats.json`, entry point `edns-sr = edns.inference.app:main` |
| CLI end-to-end | `edns-sr input.tif --hallucination --hr ref.tif --report r.json` (CPU, synthetic 256→1024) | ✅ **2.90 s**; GeoTIFF `EPSG:32631`, adjusted affine; report JSON valid |
| `run_sr()` API end-to-end | Python API with `compute_hallucination=True` | ✅ output `(4,1024,1024)`; `summary.any_hallucination` bool; `details` has 4 categories |
| Metrics API | `compute_all_metrics(sr, hr, scale=4)` | ✅ returns psnr/mse/mae/ssim/ergas/sam/sci/wavelet_hh_energy/glcm_entropy |
| Annotation protocol | `AnnotationProtocol` + `generate_report()` | ✅ returns fleiss_kappa, mean_sample_agreement, passes_threshold, etc. |
| README relative links | link checker over README/CONTRIBUTING/CHANGELOG/docs/*.md | ✅ **36 links, all resolve** |
| README internal anchors | heading-slug check | ✅ **28 anchors, none broken** |
| Secrets | secret scan (config placeholders use env refs) | ✅ **0 hits** |

**Timing note:** Real CPU inference 256→1024 measured at ~1.18 s (single tile); the end-to-end CLI run above took 2.90 s including interpreter/import. README's unverified "~50 s for 1024→4096" was softened accordingly.

---

## 6. Metrics used in README (sourced from `results/metrics/*.json`, unverified numbers corrected)

Quality (30 val pairs, full-tile 256→1024):

| Metric | EDN-S | Bicubic ×4 | Delta |
|---|---|---|---|
| PSNR (dB) | 24.8645 | 21.8329 | +3.0316 |
| SSIM | 0.7709 | 0.6285 | +0.1423 |
| MSE | 0.00329 | 0.00659 | −0.00330 |
| MAE | 0.0370 | 0.0552 | −0.0182 |
| ERGAS | 0.0514 | 0.1032 | −0.0517 |
| SAM (rad) | 0.0203 | 0.0364 | −0.0161 |

Hallucination (1,742 clean test tiles):

| Category | EDN-S | Bicubic ×4 | Delta (pp) |
|---|---|---|---|
| Spectral | 2.53% | 3.62% | −1.09 |
| Structural | 0.11% | 0.00% | +0.11 |
| Textural | 4.54% | 9.82% | −5.28 |
| **Any** | **6.89%** | 13.03% | **−6.14** |

Statistical: PSNR +3.03 dB, Cohen's d ≈ 6.19; McNemar textural p<0.001, spectral p<0.001, structural p=0.48 (NS).

---

## 7. Academic-status clarifications (honored throughout)

- Research title preserved as *proposed but unconfirmed*; EDN-S is **not** described as an approved thesis; no university/supervisor adoption implied.
- "Master A1"/"A1" never used publicly.
- **No ASAL partnership/endorsement claimed**; ALSAT-2B referenced only as application context.
- **No real ALSAT-2B experiments claimed**; Sentinel-2 + simulated degradation; hallucination evaluation is reference-based (requires HR).
- EDN-S presented as EDSR-small-based implementation, not a novel architecture.
- Canonical author: "Chekalil Aimene Charef Eddine".

---

## 8. Repo metadata (prepared, not applied without authorization)

- Description: "A PyTorch-based implementation of deep learning methods for satellite image super-resolution, featuring model training, image reconstruction, and quantitative evaluation of spectral and spatial fidelity."
- Topics prepared: deep-learning, computer-vision, satellite-imagery, super-resolution, pytorch, remote-sensing, sentinel-2, image-processing, hallucination-detection, earth-observation, python, research.
- These live in `pyproject.toml` / README badges; GitHub description/topics are **not** applied (requires manual action + authorization).

---

## 9. Next steps for the user (review before publication)

1. Review the committed diff at `1503c71` (locally, working tree clean).
2. Authorize any push / GitHub description-topic update / release if desired — none done yet.
3. Optionally apply GitHub topics/description manually via the GitHub UI.
4. If publishing a release asset, add the checkpoint `experiments/checkpoints/edsr_small_phase5_best.pt` (17.5 MB) deliberately — it is currently **not** distributed.

**Bottom line:** All documentation, assets, code fixes, and validations are complete and committed locally. Model, training, and reported results are fully preserved. No behavior-changing fixes were made; nothing is pushed.
