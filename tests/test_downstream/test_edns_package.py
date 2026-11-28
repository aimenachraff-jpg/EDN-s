"""Tests for the shipped `edns` package API (what a pip user imports).

Unlike the rest of the suite (which imports `src.*` research modules), these tests
import the installable `edns` package directly, so they verify the public surface
that PyPI publishes.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import edns
from edns import (
    SmallCNN,
    SEMANTIC_TASK_DROP_THRESHOLD,
    evaluate_downstream_classifier,
    evaluate_predictions,
    semantic_drop,
    train_classifier,
)


def test_version_matches_release():
    assert edns.__version__ == "1.1.0"


def test_semantic_drop_exported_and_correct():
    hr = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    sr = np.array([1, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
    result = semantic_drop(hr, sr)
    assert result["hr_accuracy"] == pytest.approx(0.5)
    assert result["sr_accuracy"] == pytest.approx(0.25)
    assert result["relative_drop"] == pytest.approx(0.5)
    assert result["n_hallucinated"] == 2
    assert result["detected"] is True
    assert result["threshold"] == SEMANTIC_TASK_DROP_THRESHOLD


def test_evaluate_predictions_wrapper():
    labels = np.array([0, 1, 2, 3, 4])
    hr_pred = np.array([0, 1, 2, 3, 4])
    sr_pred = np.array([0, 1, 2, 0, 4])
    result = evaluate_predictions(hr_pred, sr_pred, labels)
    assert result["n_correct_hr"] == 5
    assert result["n_correct_sr"] == 4
    assert result["semantic_hallucination_rate"] == pytest.approx(0.2)
    # relative drop = (1.0 - 0.8) / 1.0 = 0.2 > 0.15 threshold
    assert result["relative_drop"] == pytest.approx(0.2)
    assert result["detected"] is True


def test_semantic_drop_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        semantic_drop(np.ones(4, dtype=bool), np.ones(3, dtype=bool))


def test_semantic_drop_rejects_empty():
    with pytest.raises(ValueError):
        semantic_drop(np.array([], dtype=bool), np.array([], dtype=bool))


def _tiny_loader(n: int = 8, num_classes: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    images = torch.from_numpy(rng.normal(size=(n, 4, 16, 16)).astype("float32"))
    labels = torch.from_numpy(rng.integers(0, num_classes, size=n).astype("int64"))
    return DataLoader(TensorDataset(images, labels), batch_size=4)


def test_small_cnn_forward_shape():
    model = SmallCNN(in_channels=4, num_classes=10)
    batch = torch.zeros(2, 4, 16, 16)
    assert model(batch).shape == (2, 10)


def test_train_and_evaluate_classifier_smoke():
    train_loader = _tiny_loader(n=8, seed=1)
    val_loader = _tiny_loader(n=4, seed=2)
    model = SmallCNN(in_channels=4, num_classes=10)
    out = train_classifier(model, train_loader, val_loader, epochs=1, device="cpu")
    assert out["epochs_run"] == 1
    assert 0.0 <= out["best_val_accuracy"] <= 1.0
    assert out["best_state"] is not None

    metrics = evaluate_downstream_classifier(model, val_loader, device="cpu")
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert len(metrics["per_class_accuracy"]) == 10
    assert len(metrics["confusion_matrix"]) == 10


def test_evaluate_classifier_rejects_empty_loader():
    empty = DataLoader(TensorDataset(torch.zeros(0, 4, 16, 16), torch.zeros(0, dtype=torch.int64)))
    model = SmallCNN()
    with pytest.raises(ValueError):
        evaluate_downstream_classifier(model, empty, device="cpu")
