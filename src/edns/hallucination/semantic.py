"""Semantic hallucination from frozen-task predictions.

For a fixed downstream task model, the project's semantic axis is operationalised
as the relative drop in task accuracy between HR reference inputs and an SR
reconstruction, plus the per-patch rate at which the task model is correct on HR
but wrong on SR.

This is the batch/prediction-level complement to
:meth:`HallucinationDetector.detect_semantic`, which scores a single image pair
against a task model.
"""

from __future__ import annotations

from typing import Dict, Sequence, Union

import numpy as np

SEMANTIC_TASK_DROP_THRESHOLD = 0.15

NumericDict = Dict[str, Union[float, int, bool]]


def semantic_drop(
    hr_correct: Sequence[bool] | np.ndarray,
    sr_correct: Sequence[bool] | np.ndarray,
    threshold: float = SEMANTIC_TASK_DROP_THRESHOLD,
) -> NumericDict:
    """Compare per-item correctness of a frozen task model on HR vs SR inputs.

    Parameters
    ----------
    hr_correct, sr_correct
        Boolean arrays of shape ``(n,)``: did the task model get item *i* right
        when fed the HR reference / the SR reconstruction?
    threshold
        Relative accuracy drop above which semantic hallucination is declared.

    Returns
    -------
    dict
        ``hr_accuracy``, ``sr_accuracy``, ``absolute_drop``, ``relative_drop``,
        ``semantic_hallucination_rate``, ``n_hallucinated``, ``n``, ``detected``,
        ``threshold``.
    """
    hr_correct = np.asarray(hr_correct, dtype=bool)
    sr_correct = np.asarray(sr_correct, dtype=bool)
    if hr_correct.shape != sr_correct.shape:
        raise ValueError("hr_correct and sr_correct must have the same shape")
    if hr_correct.size == 0:
        raise ValueError("empty correctness arrays")

    hr_accuracy = float(hr_correct.mean())
    sr_accuracy = float(sr_correct.mean())
    absolute_drop = hr_accuracy - sr_accuracy
    relative_drop = absolute_drop / max(hr_accuracy, 1e-8)
    hallucinated = (~sr_correct) & hr_correct

    return {
        "hr_accuracy": hr_accuracy,
        "sr_accuracy": sr_accuracy,
        "absolute_drop": float(absolute_drop),
        "relative_drop": float(relative_drop),
        "semantic_hallucination_rate": float(hallucinated.mean()),
        "n_hallucinated": int(hallucinated.sum()),
        "n": int(hr_correct.size),
        "detected": bool(relative_drop > threshold),
        "threshold": float(threshold),
    }


def evaluate_predictions(
    hr_predictions: Sequence[int] | np.ndarray,
    sr_predictions: Sequence[int] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    threshold: float = SEMANTIC_TASK_DROP_THRESHOLD,
) -> NumericDict:
    """Convenience wrapper taking class predictions instead of correctness flags.

    Parameters
    ----------
    hr_predictions, sr_predictions, labels
        Integer arrays of shape ``(n,)``: predicted class on HR, predicted class
        on SR, and the ground-truth class.

    Returns
    -------
    dict
        Same fields as :func:`semantic_drop` plus ``n_correct_hr`` and
        ``n_correct_sr``.
    """
    labels = np.asarray(labels)
    hr_predictions = np.asarray(hr_predictions)
    sr_predictions = np.asarray(sr_predictions)
    if not (labels.shape == hr_predictions.shape == sr_predictions.shape):
        raise ValueError("predictions and labels must have the same shape")

    result = semantic_drop(hr_predictions == labels, sr_predictions == labels, threshold)
    result["n_correct_hr"] = int((hr_predictions == labels).sum())
    result["n_correct_sr"] = int((sr_predictions == labels).sum())
    return result
