# Phase 7 Downstream (semantic) evaluation: EuroSAT-MS fixed backbone (4,139 test patches)

Fixed-backbone protocol: a 4-band SmallCNN scene classifier (EuroSAT-MS, 10 classes)
trained on HR patches, frozen, then evaluated on HR, bicubic x4 and EDSR-small
reconstructions. A semantic hallucination is a patch the classifier classifies
correctly on HR but incorrectly on the SR reconstruction.

| Model | Accuracy | Absolute drop vs HR | Relative drop vs HR | Semantic hallucination rate | Detected (>15%) |
|---|---|---|---|---|---|
| HR (reference) | 0.9778 | - | - | - | - |
| Bicubic x4 | 0.3762 | -0.6016 | 61.5% | 60.5% | yes |
| EDSR-small | 0.4450 | -0.5327 | 54.5% | 53.6% | yes |

Classifier validation accuracy: 0.9761 (12 epochs, AdamW 1e-3, cosine schedule, seed 42).

Source: `results/metrics/phase7_eurosat.json` (Kaggle GPU run, 2026-11-28).
Caveat: EuroSAT patches are L1C TOA reflectance while the SR models were trained on
L2A surface reflectance, and the EDSR checkpoint here was trained on EuroSAT patches
rather than the Sentinel-2 checkpoint (see `docs/limitations.md`).
