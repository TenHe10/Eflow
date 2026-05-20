from __future__ import annotations

from eflow.engine.metrics import classification_metrics, confusion_matrix


def test_classification_metrics_macro_values():
    metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], num_classes=2)

    assert metrics["accuracy"] == 0.75
    assert round(metrics["precision_macro"], 4) == 0.8333
    assert round(metrics["recall_macro"], 4) == 0.75
    assert round(metrics["f1_macro"], 4) == 0.7333


def test_confusion_matrix_shape_and_counts():
    matrix = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], num_classes=2)

    assert matrix.tolist() == [[1, 1], [0, 2]]
