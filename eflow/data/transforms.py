from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from torchvision import transforms


@dataclass
class TransformConfig:
    img_size: int = 224
    crop_size: int | None = None
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    random_resized_crop: bool = True
    horizontal_flip: bool = True
    rotation: float = 0.0
    color_jitter: bool = False

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None = None) -> "TransformConfig":
        if not data:
            return cls()
        kwargs = dict(data)
        if "mean" in kwargs:
            kwargs["mean"] = tuple(kwargs["mean"])
        if "std" in kwargs:
            kwargs["std"] = tuple(kwargs["std"])
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mean"] = list(self.mean)
        data["std"] = list(self.std)
        return data


def build_transforms(config: TransformConfig | dict[str, Any] | None = None, train: bool = False):
    cfg = config if isinstance(config, TransformConfig) else TransformConfig.from_mapping(config)
    crop_size = cfg.crop_size or cfg.img_size
    ops = []
    if train:
        if cfg.random_resized_crop:
            ops.append(transforms.RandomResizedCrop(crop_size))
        else:
            ops.extend([transforms.Resize(cfg.img_size), transforms.CenterCrop(crop_size)])
        if cfg.horizontal_flip:
            ops.append(transforms.RandomHorizontalFlip())
        if cfg.rotation:
            ops.append(transforms.RandomRotation(cfg.rotation))
        if cfg.color_jitter:
            ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05))
    else:
        ops.extend([transforms.Resize(cfg.img_size), transforms.CenterCrop(crop_size)])
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=cfg.mean, std=cfg.std)])
    return transforms.Compose(ops)
