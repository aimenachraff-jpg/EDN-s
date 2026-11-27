"""Tests for semantic hallucination derived from frozen-task predictions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from src.downstream.semantic import evaluate_predictions, semantic_drop


def test_semantic_drop_no_drop():
    correct = np.ones(10, dtype=bool)
    result = semantic_drop(correct, correct)
    assert result["relative_drop"] == 0.0
    assert result["detected"] is False


def test_semantic_drop_below_threshold_not_detected():
    hr = np.ones(8, dtype=bool)
    sr = np.array([True] * 7 + [False])
    result = semantic_drop(hr, sr)
    assert result["relative_drop"] == 0.125
    assert result["detected"] is False


def test_semantic_drop_above_threshold_detected():
    hr = np.ones(10, dtype=bool)
    sr = np.array([True] * 8 + [False] * 2)
    result = semantic_drop(hr, sr)
    assert result["relative_drop"] == pytest.approx(0.2)
    assert result["detected"] is True
    assert result["n_hallucinated"] == 2


def test_evaluate_predictions_matches_manual_count():
    labels = np.array([0, 1, 2, 3])
    hr = np.array([0, 1, 2, 3])
    sr = np.array([0, 1, 0, 0])
    result = evaluate_predictions(hr, sr, labels)
    assert result["hr_accuracy"] == 1.0
    assert result["sr_accuracy"] == 0.5
    assert result["n_hallucinated"] == 2
    assert result["detected"] is True
