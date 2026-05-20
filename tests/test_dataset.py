from __future__ import annotations

import pytest

from eflow.data.dataset import ClassificationDataset
from eflow.data.parser import parse_data_spec
from eflow.data.transforms import TransformConfig, build_transforms


def test_parse_directory_data_spec(tiny_dataset):
    spec = parse_data_spec(tiny_dataset)

    assert spec.root == tiny_dataset.resolve()
    assert spec.train == tiny_dataset / "train.csv"
    assert spec.val == tiny_dataset / "val.csv"


def test_dataset_builds_stable_class_mapping(tiny_dataset):
    dataset = ClassificationDataset(
        tiny_dataset,
        tiny_dataset / "train.csv",
        transform=build_transforms(TransformConfig(img_size=32, crop_size=32), train=False),
    )

    assert dataset.class_to_idx == {"class_a": 0}
    image, label, path = dataset[0]
    assert tuple(image.shape) == (3, 32, 32)
    assert label == 0
    assert path.endswith(".png")


def test_dataset_rejects_unknown_label_with_mapping(tiny_dataset):
    with pytest.raises(ValueError, match="Labels not found"):
        ClassificationDataset(tiny_dataset, tiny_dataset / "val.csv", class_to_idx={"class_a": 0})
