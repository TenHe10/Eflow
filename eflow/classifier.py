from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from eflow.data.parser import DatasetSpec, parse_data_spec
from eflow.data.transforms import TransformConfig, build_transforms
from eflow.engine.trainer import TrainConfig, Trainer
from eflow.engine.validator import Validator, build_eval_dataset
from eflow.models import build_model
from eflow.utils.config import deep_merge, load_config
from eflow.utils.device import select_device


class Classifier:
    def __init__(
        self,
        model: str = "efficientnet_b0",
        pretrained: bool = False,
        num_classes: int | None = None,
        weights: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model
        self.pretrained = pretrained
        self.device = select_device(device)
        self.metadata: dict[str, Any] = {}
        self.class_to_idx: dict[str, int] | None = None
        self.classes: list[str] | None = None
        if weights is not None:
            self._load_weights(weights, map_location=self.device)
        else:
            if num_classes is None:
                raise ValueError("num_classes is required when weights are not provided")
            self.model = build_model(model, num_classes=num_classes, pretrained=pretrained)
            self.model.to(self.device)

    def train(
        self,
        data: str | Path | dict[str, Any],
        epochs: int | None = None,
        batch_size: int | None = None,
        lr: float | None = None,
        device: str | None = None,
        seed: int | None = None,
        workers: int | None = None,
        optimizer: str | None = None,
        output_dir: str | None = None,
        run_name: str | None = None,
        config: str | Path | None = None,
        augment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        spec = parse_data_spec(data)
        if spec.train is None:
            raise ValueError("Training requires a train split")
        config_data = load_config(config)
        train_raw = deep_merge(config_data.get("train", {}), {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "device": device,
            "seed": seed,
            "workers": workers,
            "optimizer": optimizer,
            "output_dir": output_dir,
            "run_name": run_name,
        })
        train_config = TrainConfig(**train_raw)
        transform_raw = deep_merge(config_data.get("augment", {}), augment or {})
        transform_config = TransformConfig.from_mapping(transform_raw)

        trainer = Trainer(
            model=self.model,
            model_name=self.model_name,
            train_config=train_config,
            transform_config=transform_config,
            pretrained=self.pretrained,
        )
        result = trainer.run(
            train_root=spec.root,
            train_annotation=spec.train,
            val_root=spec.root if spec.val else None,
            val_annotation=spec.val,
            class_to_idx=_names_to_mapping(spec.names),
        )
        self.class_to_idx = result["class_to_idx"]
        self.classes = [label for label, _ in sorted(self.class_to_idx.items(), key=lambda item: item[1])]
        self.metadata = {
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "num_classes": len(self.classes),
            "class_to_idx": self.class_to_idx,
            "classes": self.classes,
            "transform": transform_config.to_dict(),
        }
        return result

    def val(
        self,
        data: str | Path | dict[str, Any],
        weights: str | Path | None = None,
        split: str = "val",
        batch_size: int = 32,
        workers: int = 0,
        device: str | None = None,
        output_dir: str | Path | None = None,
        save_confusion: bool = True,
    ) -> dict[str, Any]:
        if weights is not None:
            self._load_weights(weights, map_location=select_device(device))
        spec = parse_data_spec(data)
        annotation = spec.split_path(split)
        class_to_idx = self._required_class_mapping()
        if spec.names is not None and _names_to_mapping(spec.names) != class_to_idx:
            raise ValueError("Dataset class names do not match checkpoint class mapping")

        dataset = build_eval_dataset(
            root=spec.root,
            annotation_file=annotation,
            class_to_idx=class_to_idx,
            transform_config=self.metadata.get("transform"),
        )
        validator = Validator(self.model, device or self.device)
        return validator.run(
            dataset,
            batch_size=batch_size,
            workers=workers,
            output_dir=output_dir,
            save_confusion=save_confusion,
            weight_path=weights,
        )

    @torch.no_grad()
    def predict(
        self,
        source: str | Path | list[str | Path],
        weights: str | Path | None = None,
        topk: int = 5,
        device: str | None = None,
        save: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        if weights is not None:
            self._load_weights(weights, map_location=select_device(device))
        class_to_idx = self._required_class_mapping()
        classes = [label for label, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
        transform = build_transforms(self.metadata.get("transform"), train=False)
        paths = _resolve_sources(source)
        self.model.to(device or self.device)
        self.model.eval()

        results: list[dict[str, Any]] = []
        for path in paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device or self.device)
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu()
            k = min(topk, len(classes))
            scores, indices = torch.topk(probs, k=k)
            top = [
                {"class": classes[int(idx)], "confidence": float(score)}
                for score, idx in zip(scores.tolist(), indices.tolist())
            ]
            results.append(
                {
                    "image_path": str(path),
                    "predicted_class": top[0]["class"],
                    "confidence": top[0]["confidence"],
                    "topk": top,
                }
            )
        if save is not None:
            _save_predictions(results, save)
        return results

    def _load_weights(self, weights: str | Path, map_location=None) -> None:
        checkpoint = torch.load(weights, map_location=map_location or "cpu")
        metadata = checkpoint.get("metadata")
        if not metadata:
            raise ValueError(f"Checkpoint does not contain required metadata: {weights}")
        self.model_name = metadata["model_name"]
        self.pretrained = bool(metadata.get("pretrained", False))
        self.class_to_idx = {str(k): int(v) for k, v in metadata["class_to_idx"].items()}
        self.classes = metadata.get("classes") or [label for label, _ in sorted(self.class_to_idx.items(), key=lambda item: item[1])]
        self.metadata = metadata
        self.model = build_model(self.model_name, num_classes=int(metadata["num_classes"]), pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(map_location or self.device)

    def _required_class_mapping(self) -> dict[str, int]:
        if self.class_to_idx is None:
            if self.metadata.get("class_to_idx"):
                self.class_to_idx = {str(k): int(v) for k, v in self.metadata["class_to_idx"].items()}
            else:
                raise ValueError("Class mapping is unavailable. Train first or load weights with metadata.")
        return self.class_to_idx


def _names_to_mapping(names: list[str] | None) -> dict[str, int] | None:
    if names is None:
        return None
    return {str(name): idx for idx, name in enumerate(names)}


def _resolve_sources(source: str | Path | list[str | Path]) -> list[Path]:
    raw_paths = [Path(item) for item in source] if isinstance(source, list) else [Path(source)]
    paths: list[Path] = []
    for path in raw_paths:
        if path.is_dir():
            paths.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}))
        elif path.exists():
            paths.append(path)
        else:
            raise FileNotFoundError(f"Prediction source not found: {path}")
    if not paths:
        raise ValueError(f"No images found in source: {source}")
    return paths


def _save_predictions(results: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        with path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        return
    if path.suffix.lower() == ".csv":
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "predicted_class", "confidence", "topk"])
            writer.writeheader()
            for row in results:
                writer.writerow({**row, "topk": json.dumps(row["topk"], ensure_ascii=False)})
        return
    raise ValueError("Prediction output must be a .json or .csv file")
