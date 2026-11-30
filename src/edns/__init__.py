"""
EDN-S: Enhanced Deep Network for Satellite Super-Resolution
==========================================================

A PyTorch implementation of EDSR-small for satellite imagery super-resolution.
Trained on Sentinel-2 simulated ALSAT-2B ×4 dataset.

Author: Chekalil Aimene Charef Eddine
License: MIT
"""

__version__ = "1.1.1"
__author__ = "Chekalil Aimene Charef Eddine"

from .models import (
    EDSR,
    EDSRPretrained,
    create_edsr,
    ResBlock,
    Upsampler,
)

from .inference import (
    run_sr,
    load_model,
    SRInference,
)

from .data import (
    load_sentinel2_band,
    normalize_band,
    denormalize_band,
)

from .evaluation import (
    compute_psnr,
    compute_ssim,
    compute_sam,
    compute_ergas,
    compute_all_metrics,
)

from .hallucination import (
    SEMANTIC_TASK_DROP_THRESHOLD,
    evaluate_predictions,
    semantic_drop,
    HallucinationType,
    HallucinationThresholds,
    HallucinationDetector,
)

from .downstream import (
    SmallCNN,
    train_classifier,
    evaluate_classifier as evaluate_downstream_classifier,
    predict_tensor as predict_downstream_tensor,
)

__all__ = [
    "EDSR",
    "EDSRPretrained",
    "create_edsr",
    "ResBlock",
    "Upsampler",
    "run_sr",
    "load_model",
    "SRInference",
    "load_sentinel2_band",
    "normalize_band",
    "denormalize_band",
    "compute_psnr",
    "compute_ssim",
    "compute_sam",
    "compute_ergas",
    "compute_all_metrics",
    "SEMANTIC_TASK_DROP_THRESHOLD",
    "semantic_drop",
    "evaluate_predictions",
    "HallucinationType",
    "HallucinationThresholds",
    "HallucinationDetector",
    "SmallCNN",
    "train_classifier",
    "evaluate_downstream_classifier",
    "predict_downstream_tensor",
]