from __future__ import annotations

import numpy as np


def classification_metrics(y_true: list[int], y_pred: list[int], num_classes: int) -> dict[str, float]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("Cannot compute metrics on empty predictions")

    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    accuracy = float((true == pred).mean())

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for cls_idx in range(num_classes):
        tp = float(((pred == cls_idx) & (true == cls_idx)).sum())
        fp = float(((pred == cls_idx) & (true != cls_idx)).sum())
        fn = float(((pred != cls_idx) & (true == cls_idx)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "accuracy": accuracy,
        "precision_macro": float(np.mean(precisions)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1s)),
    }


def confusion_matrix(y_true: list[int], y_pred: list[int], num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for target, pred in zip(y_true, y_pred):
        matrix[target, pred] += 1
    return matrix
