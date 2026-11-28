"""Fixed-backbone scene classifier for semantic hallucination evaluation.

A small convolutional classifier is trained on high-resolution patches, frozen,
and then evaluated on HR, bicubic and SR reconstructions of the same patches. The
drop in task accuracy between HR and SR is the project's semantic hallucination
signal (see :mod:`edns.hallucination.semantic`).

Training and evaluation use only NumPy metrics, so no scikit-learn dependency is
required.
"""

from __future__ import annotations

import copy
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

__all__ = [
    "SmallCNN",
    "set_seed",
    "train_classifier",
    "evaluate_classifier",
    "predict_tensor",
]


class SmallCNN(nn.Module):
    """Compact CNN for 64x64 four-band patches with a configurable class count."""

    def __init__(self, in_channels: int = 4, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()

        def block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(in_channels, 32), nn.MaxPool2d(2),
            block(32, 64), nn.MaxPool2d(2),
            block(64, 128), nn.MaxPool2d(2),
            block(128, 256), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "cpu",
    patience: int = 4,
    seed: int = 42,
) -> Dict:
    """Train with AdamW + cosine schedule, keeping the best validation weights."""
    set_seed(seed)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_acc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history = []
    stale = 0
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            seen += images.size(0)

        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate_classifier(model, val_loader, device=device)
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return {
        "history": history,
        "best_val_accuracy": best_acc,
        "epochs_run": len(history),
        "elapsed_s": round(time.time() - started, 1),
        "best_state": best_state,
    }


def _confusion_matrix(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def _macro_f1(cm: np.ndarray) -> float:
    """Macro-averaged F1 from a confusion matrix (zero_division counted as 0)."""
    f1_scores = []
    for index in range(cm.shape[0]):
        tp = cm[index, index]
        col_sum = cm[:, index].sum()
        row_sum = cm[index].sum()
        precision = tp / col_sum if col_sum else 0.0
        recall = tp / row_sum if row_sum else 0.0
        denom = precision + recall
        f1_scores.append(2 * precision * recall / denom if denom else 0.0)
    return float(np.mean(f1_scores)) if f1_scores else 0.0


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module, loader: DataLoader, device: str = "cpu", num_classes: int = 10
) -> Dict:
    """Return accuracy, macro-F1, per-class accuracy and raw predictions."""
    model.eval()
    all_preds = []
    all_labels = []
    for images, labels in loader:
        logits = model(images.to(device))
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())

    preds = np.concatenate(all_preds) if all_preds else np.array([], dtype=int)
    labels = np.concatenate(all_labels) if all_labels else np.array([], dtype=int)
    if labels.size == 0:
        raise ValueError("empty evaluation loader")

    cm = _confusion_matrix(labels, preds, num_classes)
    per_class_accuracy = []
    for index in range(num_classes):
        support = cm[index].sum()
        per_class_accuracy.append(float(cm[index, index] / support) if support else 0.0)

    return {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": _macro_f1(cm),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": cm.tolist(),
        "predictions": preds.tolist(),
        "labels": labels.tolist(),
    }


@torch.no_grad()
def predict_tensor(model: nn.Module, batch: torch.Tensor, device: str = "cpu") -> np.ndarray:
    """Return argmax class predictions for a single normalised batch."""
    model.eval()
    return model(batch.to(device)).argmax(dim=1).cpu().numpy()
