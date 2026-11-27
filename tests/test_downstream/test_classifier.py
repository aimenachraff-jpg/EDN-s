"""Tests for the Phase 7 classifier and training loop (synthetic data)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.downstream.classifier import SmallCNN, evaluate_classifier, train_classifier


def test_smallcnn_output_shape():
    model = SmallCNN(in_channels=4, num_classes=10)
    logits = model(torch.randn(2, 4, 64, 64))
    assert logits.shape == (2, 10)


def test_evaluate_classifier_perfect_predictions():
    model = SmallCNN()
    model.eval()
    # Force the head to map every input to class 3.
    with torch.no_grad():
        model.head[-1].weight.zero_()
        model.head[-1].bias.zero_()
        model.head[-1].bias[3] = 10.0
    images = torch.randn(6, 4, 64, 64)
    labels = torch.full((6,), 3, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=3)
    metrics = evaluate_classifier(model, loader)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] > 0.0
    assert metrics["per_class_accuracy"][3] == 1.0


def test_train_classifier_smoke():
    torch.manual_seed(0)
    images = torch.randn(8, 4, 64, 64)
    labels = torch.randint(0, 10, (8,))
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    model = SmallCNN()
    result = train_classifier(model, loader, loader, epochs=1, patience=1)
    assert result["epochs_run"] == 1
    assert result["best_state"] is not None
    assert 0.0 <= result["best_val_accuracy"] <= 1.0
