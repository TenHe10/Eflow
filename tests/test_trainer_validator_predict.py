from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from eflow.data.transforms import TransformConfig
from eflow.engine.trainer import TrainConfig, Trainer
from eflow.engine.validator import Validator, build_eval_dataset
from eflow.classifier import Classifier


class TinyModel(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def test_trainer_writes_checkpoints(tiny_dataset, tmp_path: Path):
    model = TinyModel(num_classes=1)
    trainer = Trainer(
        model=model,
        model_name="tiny",
        train_config=TrainConfig(epochs=1, batch_size=1, lr=1e-3, output_dir=str(tmp_path), run_name="run"),
        transform_config=TransformConfig(img_size=32, crop_size=32, random_resized_crop=False),
    )

    result = trainer.run(tiny_dataset, tiny_dataset / "train.csv")

    assert Path(result["best"]).exists()
    assert Path(result["last"]).exists()
    assert (tmp_path / "run" / "metrics.jsonl").exists()


def test_validator_returns_metrics(tiny_dataset, tmp_path: Path):
    dataset = build_eval_dataset(
        tiny_dataset,
        tiny_dataset / "val.csv",
        class_to_idx={"class_b": 0},
        transform_config=TransformConfig(img_size=32, crop_size=32).to_dict(),
    )
    result = Validator(TinyModel(num_classes=1)).run(dataset, batch_size=1, output_dir=tmp_path)

    assert "accuracy" in result["metrics"]
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "confusion_matrix.png").exists()


def test_classifier_predict_from_checkpoint(tiny_dataset, tmp_path: Path):
    model = TinyModel(num_classes=1)
    checkpoint = {
        "state_dict": model.state_dict(),
        "metadata": {
            "model_name": "tiny",
            "pretrained": False,
            "num_classes": 1,
            "class_to_idx": {"class_a": 0},
            "classes": ["class_a"],
            "transform": TransformConfig(img_size=32, crop_size=32).to_dict(),
        },
    }
    weights = tmp_path / "tiny.pt"
    torch.save(checkpoint, weights)

    original_build = Classifier.__dict__["_load_weights"]

    def load_tiny(self, weights, map_location=None):
        ckpt = torch.load(weights, map_location=map_location or "cpu")
        self.model_name = "tiny"
        self.pretrained = False
        self.class_to_idx = {"class_a": 0}
        self.classes = ["class_a"]
        self.metadata = ckpt["metadata"]
        self.model = TinyModel(num_classes=1)
        self.model.load_state_dict(ckpt["state_dict"])

    try:
        Classifier._load_weights = load_tiny
        classifier = Classifier(weights=weights)
        result = classifier.predict(tiny_dataset / "images" / "a_1.png", topk=1, save=tmp_path / "predictions.json")
    finally:
        Classifier._load_weights = original_build

    assert result[0]["predicted_class"] == "class_a"
    assert (tmp_path / "predictions.json").exists()
