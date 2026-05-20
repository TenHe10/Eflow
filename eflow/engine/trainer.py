from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from eflow.data.dataloader import build_dataloader
from eflow.data.dataset import ClassificationDataset
from eflow.data.transforms import TransformConfig, build_transforms
from eflow.engine.validator import Validator
from eflow.utils.device import select_device
from eflow.utils.logger import get_logger
from eflow.utils.seed import set_seed


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-3
    device: str | None = None
    seed: int | None = 42
    workers: int = 0
    optimizer: str = "adamw"
    output_dir: str = "outputs"
    run_name: str | None = None


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        train_config: TrainConfig,
        transform_config: TransformConfig,
        pretrained: bool = False,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.train_config = train_config
        self.transform_config = transform_config
        self.pretrained = pretrained
        self.device = select_device(train_config.device)
        self.logger = get_logger()
        self.model.to(self.device)

    def run(
        self,
        train_root: str | Path,
        train_annotation: str | Path,
        val_root: str | Path | None = None,
        val_annotation: str | Path | None = None,
        class_to_idx: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        cfg = self.train_config
        set_seed(cfg.seed)
        run_name = cfg.run_name or f"{self.model_name.replace('/', '_')}"
        output_dir = Path(cfg.output_dir) / run_name
        output_dir.mkdir(parents=True, exist_ok=True)

        train_dataset = ClassificationDataset(
            root=train_root,
            annotation_file=train_annotation,
            class_to_idx=class_to_idx,
            transform=build_transforms(self.transform_config, train=True),
        )
        model_num_classes = getattr(self.model, "num_classes", None)
        if model_num_classes is not None and int(model_num_classes) != len(train_dataset.classes):
            raise ValueError(
                f"Model num_classes={model_num_classes} does not match dataset classes={len(train_dataset.classes)}"
            )
        val_dataset = None
        if val_root is not None and val_annotation is not None:
            val_dataset = ClassificationDataset(
                root=val_root,
                annotation_file=val_annotation,
                class_to_idx=train_dataset.class_to_idx,
                transform=build_transforms(self.transform_config, train=False),
            )

        loader = build_dataloader(train_dataset, cfg.batch_size, cfg.workers, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = self._build_optimizer(cfg.optimizer, cfg.lr)
        best_metric = -1.0
        history: list[dict[str, Any]] = []

        metadata = self._metadata(train_dataset)
        with (output_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump({"train": asdict(cfg), "metadata": metadata}, f, sort_keys=False, allow_unicode=True)

        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            total_loss = 0.0
            for images, targets, _ in loader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * images.size(0)

            train_loss = total_loss / len(train_dataset)
            record: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }

            if val_dataset is not None:
                val_result = Validator(self.model, self.device).run(
                    val_dataset,
                    batch_size=cfg.batch_size,
                    workers=cfg.workers,
                    output_dir=output_dir / "val",
                    save_json=True,
                    save_confusion=True,
                )
                record.update({f"val_{k}": v for k, v in val_result["metrics"].items()})
                score = val_result["metrics"]["accuracy"]
            else:
                score = -train_loss

            history.append(record)
            self._append_jsonl(output_dir / "metrics.jsonl", record)
            self.logger.info(
                "epoch=%s/%s loss=%.4f lr=%.6g val_acc=%s",
                epoch,
                cfg.epochs,
                train_loss,
                optimizer.param_groups[0]["lr"],
                f"{record['val_accuracy']:.4f}" if "val_accuracy" in record else "n/a",
            )

            self._save_checkpoint(output_dir / "last.pt", metadata, epoch, optimizer)
            if score > best_metric:
                best_metric = score
                self._save_checkpoint(output_dir / "best.pt", metadata, epoch, optimizer)

        return {
            "output_dir": str(output_dir),
            "best": str(output_dir / "best.pt"),
            "last": str(output_dir / "last.pt"),
            "history": history,
            "class_to_idx": train_dataset.class_to_idx,
        }

    def _build_optimizer(self, name: str, lr: float):
        lowered = name.lower()
        if lowered == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=lr)
        if lowered == "sgd":
            return torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        if lowered == "adamw":
            return torch.optim.AdamW(self.model.parameters(), lr=lr)
        raise ValueError(f"Unsupported optimizer: {name}")

    def _metadata(self, dataset: ClassificationDataset) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "num_classes": len(dataset.classes),
            "class_to_idx": dataset.class_to_idx,
            "classes": dataset.classes,
            "transform": self.transform_config.to_dict(),
        }

    def _save_checkpoint(self, path: Path, metadata: dict[str, Any], epoch: int, optimizer) -> None:
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "metadata": metadata,
                "epoch": epoch,
                "optimizer": optimizer.state_dict(),
            },
            path,
        )

    @staticmethod
    def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
