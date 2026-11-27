# Finish Missing Work — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close every open item in MASTER2-A1: restore the lost thesis, recover or re-run the Phase 5b models, run the deferred Phase 7 downstream evaluation (including semantic hallucination), and bring documentation/results back in sync.

**Architecture:** Restore the thesis from git history (`eb3809e`) and keep the compiled PDF. For Phase 5b, recover Kaggle kernel outputs if credentials allow; otherwise prepare a model-agnostic evaluation script and relaunch once a fresh token is supplied. For Phase 7, use the approved EuroSAT benchmark (MD-208): train a small 4-band classifier on HR patches, freeze it, and evaluate HR / bicubic ×4 / EDSR-small (and Phase 5b models when available) on identical degraded inputs. Record semantic hallucination as the relative task drop versus HR.

**Tech Stack:** Python 3.10, PyTorch 2.3 (CPU), numpy, rasterio, scikit-learn, pytest, LaTeX (MiKTeX), Kaggle CLI.

**Spec:** `AGENTS.md` phase plan + `docs/methodology_decisions.md` (MD-207 fixed-backbone, MD-208 datasets) + `README.md` limitations.

## Global Constraints

- Never fabricate results; every number must come from a JSON/CSV artifact written by an executed script.
- Fixed-backbone protocol: task model trained on HR, frozen before SR evaluation.
- Train/val/test splits are temporal for Sentinel-2 and stratified for EuroSAT; seed 42.
- Do not push to GitHub, publish releases, or change remote settings.
- Dataset download > 1 GB requires explicit approval; the user approved completing all missed work on 2026-11-27.
- Training runs > 30 min require approval; the user approved completing all missed work on 2026-11-27.

## Review Focus

- EuroSAT patches are L1C TOA reflectance while the SR model was trained on L2A surface reflectance — document the domain gap.
- A classifier can "cheat" on SR artifacts; freeze it and never fine-tune on SR outputs.
- A degenerate classifier (predicting one class) must fail the sanity check before any SR result is reported.
- Kaggle 401 must be resolved with a fresh token; never guess credentials or fake checkpoints.
- The thesis PDF must compile after any content edit; a stale PDF is not acceptable.

---

### Task 1: Restore the thesis

**Files:**
- Restore: `thesis/**` from commit `eb3809e`
- Verify: `thesis/main.pdf`

**Interfaces:**
- Produces: a working `thesis/` tree and a 24-page PDF.

- [x] **Step 1: Restore the full thesis tree**

Run: `git checkout eb3809e -- thesis`
Expected: 29 files restored, including `main.pdf` (5.9 MB).

- [x] **Step 2: Verify the PDF**

Run: `python -c "import pypdf; print(len(pypdf.PdfReader('thesis/main.pdf').pages))"`
Expected: `24`.

- [ ] **Step 3: Commit**

```bash
git add thesis
git commit -m "restore: thesis source and compiled PDF from eb3809e"
```

---

### Task 2: Recover Phase 5b Kaggle outputs (SwinIR + Real-ESRGAN)

**Files:**
- Read: `data/kaggle_stage_swinir/kernel-metadata.json`
- Read: `data/kaggle_stage_realesrgan/kernel-metadata.json`
- Create: `scripts/phase5b_eval.py`

**Interfaces:**
- Consumes: `experiments/checkpoints/*.pt`, `data/interim/pairs/`
- Produces: `results/metrics/phase5b_<model>_eval.json`, `results/metrics/phase5b_<model>_hallucination.json`

- [ ] **Step 1: Check Kaggle credentials**

Run: `kaggle kernels list --user aymencharafedn`
Expected: list of kernels. If `401 Client Error: Unauthorized`, stop and request a fresh API token from the user; do not fabricate outputs.

- [ ] **Step 2: Check each kernel status and download outputs**

Run: `kaggle kernels status aymencharafedn/phase-5-swinir-base-x4-training-v2` and `kaggle kernels status aymencharafedn/phase-5-real-esrgan-x4-training`
Expected: `complete` or `running`/`failed` with a log. Download completed outputs with `kaggle kernels output ... -p experiments/checkpoints`.

- [ ] **Step 3: Write the model-agnostic evaluation script**

Create `scripts/phase5b_eval.py` that accepts `--model edsr|swinir|realesrgan --checkpoint PATH --config PATH` and reuses the Phase 5/6 evaluation functions on the 30 validation pairs and the 1,742 clean test tiles. It must write metrics JSON plus a per-tile JSONL.

- [ ] **Step 4: Regression-test the script with the EDSR checkpoint**

Run: `python scripts/phase5b_eval.py --model edsr --checkpoint experiments/checkpoints/edsr_small_phase5_best.pt --smoke`
Expected: EDSR metrics within rounding of `results/metrics/phase5_edsr_small_eval.json`.

- [ ] **Step 5: Run for any recovered checkpoints**

Run the same script for SwinIR and Real-ESRGAN checkpoints.
Expected: two new JSON files; update `results/tables/` after both exist.

---

### Task 3: Phase 7 downstream evaluation (EuroSAT)

**Files:**
- Create: `src/downstream/eurosat.py` (dataset + 4-band loader)
- Create: `src/downstream/classifier.py` (SmallCNN + train/eval helpers)
- Create: `src/downstream/semantic.py` (semantic hallucination from predictions)
- Create: `scripts/phase7_downstream.py` (end-to-end run)
- Create: `tests/test_downstream/test_eurosat.py`, `tests/test_downstream/test_classifier.py`, `tests/test_downstream/test_semantic.py`

**Interfaces:**
- `EuroSATDataset(root, split, bands=(2,3,4,8), transform=None) -> (tensor[4,64,64], label:int)`
- `SmallCNN(in_channels=4, num_classes=10) -> logits[B,10]`
- `train_classifier(model, train_loader, val_loader, epochs, lr, device) -> history`
- `semantic_drop(hr_correct, sr_correct) -> {"absolute_drop": float, "relative_drop": float, "detected": bool}`
- `evaluate_models(sr_outputs, classifier, labels) -> {model: {"accuracy": float, "macro_f1": float, "semantic_hallucination_rate": float}}`

- [ ] **Step 1: Download and extract EuroSAT MS**

Download `EuroSAT_MS.zip` (2.07 GB) from Zenodo record 7711810 into `data/raw/eurosat/`, verify size, extract.
Expected: 27,000 `.tif` patches under `data/raw/eurosat/`.

- [ ] **Step 2: Write failing loader test**

Test that one sample has shape `(4, 64, 64)`, dtype float32, values in `[0, 1]`, and label in `[0, 9]`.

- [ ] **Step 3: Implement `eurosat.py`**

Select B2/B3/B4/B8 (indices 1/2/3/7), divide by 10000, clip to `[0, 1]`; stratified 70/15/15 split with seed 42 written to `data/splits/eurosat_{train,val,test}.csv`.

- [ ] **Step 4: Write failing classifier/metric tests**

Forward pass shape `[2, 10]`; perfect predictions give accuracy 1.0 and semantic drop 0.0; a classifier with 12.5% relative drop is not detected, 20% is detected.

- [ ] **Step 5: Implement `classifier.py` and `semantic.py`**

SmallCNN: four conv blocks (32/64/128/256), global average pool, dropout 0.3, linear 10. Train with AdamW 1e-3, cosine schedule, 15 epochs, batch 128, seed 42. Early stop on val accuracy.

- [ ] **Step 6: Train and sanity-check**

Run `python scripts/phase7_downstream.py --stage train`.
Expected: val accuracy ≥ 0.80 and every class predicted at least once; otherwise stop and report.

- [ ] **Step 7: Evaluate HR / bicubic / EDSR**

Degrade each test HR patch with `create_degradation().forward_ms_only`, upsample with bicubic and EDSR-small, classify all three.
Expected: `results/metrics/phase7_eurosat.json` with per-model accuracy, macro-F1, and semantic hallucination rate; HR is the ceiling.

- [ ] **Step 8: Add Phase 5b models when available**

Pass any recovered checkpoints through the same script.
Expected: one JSON per model; no fabricated numbers.

---

### Task 4: Integrate results and documentation

**Files:**
- Modify: `README.md`, `AGENTS.md`, `PROJECT_UPDATE.md`, `docs/limitations.md`, `thesis/chapters/phase5.tex`, `thesis/chapters/phase6.tex`, `thesis/chapters/conclusion.tex`
- Add: `results/tables/phase7_eurosat_table.md`
- Commit: `FINAL_REVIEW_REPORT.md`, restored thesis, new results

- [ ] **Step 1: Update status tables with verified artifacts**
- [ ] **Step 2: Add a Phase 7 section to the thesis** (or mark it explicitly as future work if the run could not be completed)
- [ ] **Step 3: Recompile the thesis**

Run: `pdflatex -interaction=nonstopmode main.tex` in `thesis/` (twice, plus `bibtex`).
Expected: PDF rebuilt with no unresolved references.

- [ ] **Step 4: Run the full test suite**

Run: `python -m pytest tests/ -q`
Expected: ≥ 246 passed, 0 failed.

- [ ] **Step 5: Commit everything**

```bash
git add README.md AGENTS.md PROJECT_UPDATE.md docs/limitations.md thesis results src/downstream scripts/phase7_downstream.py scripts/phase5b_eval.py tests/test_downstream FINAL_REVIEW_REPORT.md
git commit -m "feat: complete Phase 5b eval, Phase 7 downstream, restore thesis"
```
