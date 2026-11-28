"""Downstream task evaluation for semantic hallucination detection.

Provides the fixed-backbone protocol components: a trainable scene classifier
(:class:`SmallCNN`) and the batch-level semantic hallucination statistics re-exported
from :mod:`edns.hallucination.semantic`.
"""

from .classifier import (
    SmallCNN,
    evaluate_classifier,
    predict_tensor,
    set_seed,
    train_classifier,
)
from ..hallucination.semantic import (
    SEMANTIC_TASK_DROP_THRESHOLD,
    evaluate_predictions,
    semantic_drop,
)

__all__ = [
    "SmallCNN",
    "train_classifier",
    "evaluate_classifier",
    "predict_tensor",
    "set_seed",
    "SEMANTIC_TASK_DROP_THRESHOLD",
    "semantic_drop",
    "evaluate_predictions",
]
