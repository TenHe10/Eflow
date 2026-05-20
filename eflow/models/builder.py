from __future__ import annotations

from eflow.models.efficientnet import EfficientNetClassifier


def build_model(backbone: str, num_classes: int, pretrained: bool = False) -> EfficientNetClassifier:
    if not backbone:
        raise ValueError("Model backbone name must not be empty")
    return EfficientNetClassifier(backbone=backbone, num_classes=num_classes, pretrained=pretrained)
