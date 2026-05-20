from __future__ import annotations

from torch.utils.data import DataLoader

from eflow.data.dataset import ClassificationDataset


def build_dataloader(
    dataset: ClassificationDataset,
    batch_size: int,
    workers: int = 0,
    shuffle: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
    )
