from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from eflow.data.dataloader import build_dataloader
from eflow.data.dataset import ClassificationDataset
from eflow.data.transforms import TransformConfig, build_transforms
from eflow.engine.metrics import classification_metrics, confusion_matrix
from eflow.utils.device import select_device
from eflow.visualization.confusion_matrix import save_confusion_matrix


class Validator:
    def __init__(self, model: nn.Module, device: str | torch.device | None = None) -> None:
        self.model = model
        self.device = select_device(device)
        self.model.to(self.device)

    @torch.no_grad()
    def run(
        self,
        dataset: ClassificationDataset,
        batch_size: int = 32,
        workers: int = 0,
        output_dir: str | Path | None = None,
        save_json: bool = True,
        save_confusion: bool = True,
        weight_path: str | Path | None = None,
    ) -> dict[str, Any]:
        loader = build_dataloader(dataset, batch_size=batch_size, workers=workers, shuffle=False)
        self.model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()

        for images, targets, _ in loader:
            images = images.to(self.device)
            targets = targets.to(self.device)
            logits = self.model(images)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

        metrics = classification_metrics(y_true, y_pred, len(dataset.classes))
        metrics["loss"] = total_loss / len(dataset)
        result: dict[str, Any] = {
            "dataset": str(dataset.annotation_file),
            "weights": str(weight_path) if weight_path else None,
            "num_classes": len(dataset.classes),
            "classes": dataset.classes,
            "metrics": metrics,
        }

        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            matrix = confusion_matrix(y_true, y_pred, len(dataset.classes))
            if save_confusion:
                result["confusion_matrix"] = str(save_confusion_matrix(matrix, dataset.classes, out / "confusion_matrix.png"))
            if save_json:
                with (out / "metrics.json").open("w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
        return result


def build_eval_dataset(
    root: str | Path,
    annotation_file: str | Path,
    class_to_idx: dict[str, int],
    transform_config: TransformConfig | dict[str, Any] | None = None,
) -> ClassificationDataset:
    return ClassificationDataset(
        root=root,
        annotation_file=annotation_file,
        class_to_idx=class_to_idx,
        transform=build_transforms(transform_config, train=False),
    )
