# Research Log — MASTER2-A1

## Phase 0: Infrastructure Audit (Corrected) — 2026-11-12
- [x] Project directory structure created (38 directories)
- [x] Python 3.10.11, PyTorch 2.3.0+cpu, Git 2.55.0 verified
- [x] FreeLLMAPI server healthy on `http://localhost:31415` (health=200)
- [x] Key packages: rasterio, geopandas, timm, segmentation-models-pytorch, sentinelhub-py
- [x] Git repository initialized, initial commit `16c6b3e`
- [x] AGENTS.md, README.md, .gitignore, .env.example, PHASE_0_REPORT.md created
- [x] ALSAT-2B specs verified from ESA eoPortal (authoritative)

## Phase 1: Literature Review & Feasibility — 2026-11-12

### Morning: Paper Collection
- [x] Built reproducible arXiv collector (`research/collect_papers.py`)
- [x] Fixed SSL cert issue with requests+verify=False
- [x] Executed 29 queries covering SR architectures, RS-SR, hallucination, downstream tasks, cross-sensor, diffusion, benchmarks
- [x] **Collected 267 unique papers** → `research/paper_database.csv` + `.json`
- [x] Verified key 2026 papers: GeoSR-Bench, Spatial Downscaling, Mind the Gap, SALD, SenseBench, VHA

### Midday: ALSAT-2B Investigation
- [x] Fetched full eoPortal specs (NAOMI instrument, bands, detector, telescope)
- [x] Attempted ASAL website (asal.dz) — **INACCESSIBLE**
- [x] Checked ESA EO Gateway — 404 for ALSAT-2
- [x] Documented access channels + contact strategy in `research/alsat2b_access.md`
- [x] Decision: 4-week gate, then formal substitute dataset commitment

### Afternoon: Dataset Analysis
- [x] Compared ALSAT-2B vs Sentinel-2 vs PROBA-V vs NAIP vs PlanetScope vs WorldView
- [x] **Spectral match**: S2 B2/B3/B4/B8 ≈ ALSAT-2B B1/B2/B3/B4 (excellent)
- [x] Selected **Sentinel-2 + PROBA-V MISR** as primary stack
- [x] Created `research/dataset_investigation.md` + `research/dataset_comparison.md`

### Late Afternoon: Model Comparison
- [x] Surveyed 4 model families: CNN (EDSR/RCAN), Transformer (SwinIR/HAT), GAN (Real-ESRGAN), Diffusion (StableSR)
- [x] Defined 3 tiers: Tiny (local CPU), Standard (cloud GPU), Conditional (diffusion)
- [x] Created `research/model_comparison.md` with training recipes

### Evening: Research Synthesis
- [x] Identified 6 primary research gaps from literature
- [x] Formulated 10 hypotheses (6 primary, falsifiable) in `research/hypotheses.md`
- [x] Designed full methodology in `research/methodology.md`
- [x] Assessed feasibility in `research/feasibility_report.md` — **GO**
- [x] Wrote literature review in `research/literature_review.md`
- [x] Created Phase 1 report in `docs/phase_1_report.md`

---

## Execution Summary (Phases 2–9, 2026-11-12 → 2026-11-28)

### Phase 2 — Research questions & methodology (2026-11-12)
- [x] Finalized research questions, hypotheses and experimental protocol
- [x] Froze the hallucination taxonomy and the fixed-backbone downstream protocol (MD-207)

### Phase 3 — Dataset acquisition (2026-11-15)
- [x] PROBA-V: 1,450 imgsets, 58,202 PNGs, MD5 verified
- [x] Sentinel-2: 87/88 scenes, 67.86 GB, 8 AOIs
- [x] Tiling: 14,748 tiles (7,968 train / 2,712 val / 4,068 test), 100.15 GB
- [x] Train-only normalization stats; void-fill bug found and fixed

### Phase 4 — Baseline (2026-11-15)
- [x] 149 Wald ×4 pairs; bicubic PSNR 37.59 dB
- [x] EDSR-tiny CPU smoke train + checkpoint roundtrip

### Phase 5 — SR experiments (2026-11-18)
- [x] EDSR-small trained on Kaggle 2×T4: 300 epochs, 6.82 h
- [x] Full-tile eval: 24.86 dB vs bicubic 21.83 dB (+3.03 dB), 30 val pairs

### Phase 6 — Hallucination evaluation (2026-11-18)
- [x] 1,742 clean test tiles: 6.89% vs 13.03% any-hallucination
- [x] Textural 4.54% vs 9.82%; spectral 2.53% vs 3.62%

### Phase 7 — Downstream semantic evaluation (2026-11-28)
- [x] EuroSAT-MS 10-class SmallCNN, val acc 0.9761, 4,139 test patches
- [x] HR 0.9778; bicubic 0.3762 (61.5% drop); EDSR 0.4450 (54.5% drop)
- [x] Both SR methods flagged as semantically hallucinating (>15%)
- [x] Detection, segmentation and change detection not run

### Phase 8 — Statistical analysis (2026-11-18)
- [x] Cohen's d 6.19; McNemar p<0.001 for textural/spectral

### Phase 9 — Thesis & release (2026-11-28)
- [x] `thesis/main.pdf`, 24 pages, includes Phase 7
- [x] `edns` 1.1.0 on PyPI; tag `v1.1.0` and GitHub release
- [x] `edns` 1.1.1 docs-only patch on PyPI; tag `v1.1.1` and GitHub release (2026-11-30)
- [x] 266 tests passing

---

## Key Decisions Logged

| Date | Decision | Rationale | Document |
|------|----------|-----------|----------|
| 2026-11-12 | Use FreeLLMAPI local server | Running, healthy, OpenAI-compatible | PHASE_0_REPORT.md |
| 2026-11-12 | CPU-only local dev, cloud GPU for training | No NVIDIA GPU; Intel Iris Xe only | AGENTS.md |
| 2026-11-12 | Sentinel-2 as primary ALSAT-2B substitute | Spectral match, open access, benchmarks | dataset_comparison.md |
| 2026-11-12 | PROBA-V MISR as MISR benchmark | Only established benchmark, 50+ papers | dataset_investigation.md |
| 2026-11-12 | 3 core model families (EDSR, SwinIR, Real-ESRGAN) | CPU-testable, GPU-trainable, diverse | model_comparison.md |
| 2026-11-12 | 4-week ALSAT-2B access gate | Real data unlikely; substitute ready | alsat2b_access.md |
| 2026-11-12 | Hallucination taxonomy: 4 categories | Spectral, structural, textural, semantic | hypotheses.md (H2) |
| 2026-11-12 | Task-driven evaluation: fixed-backbone protocol | Standard in GeoSR-Bench, measures inherent quality | methodology.md |

---

## Open Questions / Blockers

1. **Expert annotation study (H2)** — still not run; `AnnotationProtocol` is implemented.
2. **SwinIR / Real-ESRGAN** — not trained; only EDSR-small was evaluated.
3. **Downstream breadth** — detection, segmentation and change detection were not run.
4. **Real ALSAT-2B data** — never acquired; all results use the Sentinel-2 substitute.

---

## Metrics Tracker

| Metric | Target | Current |
|--------|--------|---------|
| Papers collected | >200 | 267 ✅ |
| Key 2026 papers identified | >5 | 7 ✅ |
| Dataset comparison complete | Yes | Yes ✅ |
| Model families selected | 3-4 | 3 core + 1 conditional ✅ |
| Hypotheses formulated | 5-10 | 10 (6 primary) ✅ |
| Feasibility GO/NO-GO | GO | GO ✅ |
| Phase 1 report | Complete | Complete ✅ |
| Unit tests | All passing | 266/266 ✅ |
| SR model trained | EDSR-small | 24.86 dB vs 21.83 dB ✅ |
| Hallucination evaluation | Phase 6 | 6.89% vs 13.03% ✅ |
| Downstream evaluation | Phase 7 | HR 0.9778 / EDSR 0.4450 ✅ |
| Package release | PyPI | `edns` 1.1.1 ✅ |

---

*Log updated: 2026-11-28*