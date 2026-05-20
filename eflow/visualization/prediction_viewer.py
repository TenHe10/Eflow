from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def save_prediction_preview(image_path: str | Path, output_path: str | Path, title: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 28), fill=(0, 0, 0))
        draw.text((8, 8), title, fill=(255, 255, 255))
        image.save(path)
    return path
