from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset

from eflow.data.parser import parse_annotations


class ClassificationDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        annotation_file: str | Path,
        class_to_idx: dict[str, int] | None = None,
        transform: Callable | None = None,
    ) -> None:
        self.root = Path(root)
        self.annotation_file = Path(annotation_file)
        self.samples = parse_annotations(self.annotation_file, self.root)
        self.transform = transform

        labels = [sample["label"] for sample in self.samples]
        if class_to_idx is None:
            classes = sorted(set(labels), key=_label_sort_key)
            self.class_to_idx = {label: idx for idx, label in enumerate(classes)}
        else:
            self.class_to_idx = {str(label): int(idx) for label, idx in class_to_idx.items()}
            unknown = sorted(set(labels) - set(self.class_to_idx))
            if unknown:
                raise ValueError(f"Labels not found in class mapping: {unknown}")
        self.classes = [label for label, _ in sorted(self.class_to_idx.items(), key=lambda item: item[1])]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image_path = self.root / sample["image_path"]
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = self.class_to_idx[sample["label"]]
        return image, label, str(image_path)


def _label_sort_key(label: str):
    return (0, int(label)) if label.isdigit() else (1, label)
