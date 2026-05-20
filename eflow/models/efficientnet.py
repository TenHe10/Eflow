from __future__ import annotations

import torch
from torch import nn

try:
    import timm
except ImportError as exc:  # pragma: no cover
    raise ImportError("timm is required to build EfficientNet models. Install project dependencies first.") from exc


class EfficientNetClassifier(nn.Module):
    def __init__(self, backbone: str, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.num_classes = num_classes
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        feat_dim = self.backbone.num_features
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)
