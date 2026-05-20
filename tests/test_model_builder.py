from __future__ import annotations

import torch

from eflow.models import build_model


def test_build_model_forward_shape():
    model = build_model("efficientnet_b0", num_classes=3, pretrained=False)
    model.eval()

    with torch.no_grad():
        output = model(torch.randn(1, 3, 224, 224))

    assert tuple(output.shape) == (1, 3)
