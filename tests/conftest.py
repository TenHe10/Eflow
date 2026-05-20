from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("PIL")

from PIL import Image


@pytest.fixture()
def tiny_dataset(tmp_path: Path) -> Path:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    samples = [
        ("a_1.png", "class_a", (255, 0, 0)),
        ("a_2.png", "class_a", (220, 0, 0)),
        ("b_1.png", "class_b", (0, 255, 0)),
        ("b_2.png", "class_b", (0, 220, 0)),
    ]
    for filename, _, color in samples:
        Image.new("RGB", (32, 32), color=color).save(image_dir / filename)

    rows = ["image_path,label"]
    for filename, label, _ in samples[:2]:
        rows.append(f"images/{filename},{label}")
    (tmp_path / "train.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = ["image_path,label"]
    for filename, label, _ in samples[2:]:
        rows.append(f"images/{filename},{label}")
    (tmp_path / "val.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return tmp_path
