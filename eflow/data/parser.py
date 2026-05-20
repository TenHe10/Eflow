from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetSpec:
    root: Path
    train: Path | None = None
    val: Path | None = None
    test: Path | None = None
    names: list[str] | None = None

    def split_path(self, split: str) -> Path:
        value = getattr(self, split, None)
        if value is None:
            raise ValueError(f"Dataset split '{split}' is not configured")
        return value


def parse_data_spec(data: str | Path | dict[str, Any]) -> DatasetSpec:
    if isinstance(data, dict):
        raw = data
        base = Path(raw.get("path") or raw.get("root") or ".")
    else:
        path = Path(data)
        if path.is_file():
            with path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            if not isinstance(raw, dict):
                raise ValueError(f"Data config must be a mapping: {path}")
            base = Path(raw.get("path") or raw.get("root") or path.parent)
        else:
            raw = {}
            base = path

    root = base.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    def resolve_split(name: str) -> Path | None:
        split_value = raw.get(name)
        if split_value is None:
            candidate_csv = root / f"{name}.csv"
            candidate_txt = root / f"{name}.txt"
            if candidate_csv.exists():
                return candidate_csv
            if candidate_txt.exists():
                return candidate_txt
            return None
        split_path = Path(split_value)
        if not split_path.is_absolute():
            split_path = root / split_path
        return split_path

    names = raw.get("names") or raw.get("classes")
    if isinstance(names, dict):
        names = [name for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
    if names is not None and not isinstance(names, list):
        raise ValueError("'names' must be a list or index-to-name mapping")

    return DatasetSpec(
        root=root,
        train=resolve_split("train"),
        val=resolve_split("val"),
        test=resolve_split("test"),
        names=[str(name) for name in names] if names else None,
    )


def parse_annotations(annotation_file: str | Path, root: str | Path) -> list[dict[str, str]]:
    path = Path(annotation_file)
    if not path.exists():
        raise FileNotFoundError(f"Annotation file not found: {path}")
    if path.suffix.lower() == ".csv":
        rows = _read_csv(path)
    elif path.suffix.lower() == ".txt":
        rows = _read_txt(path)
    else:
        raise ValueError(f"Unsupported annotation format: {path.suffix}")

    if not rows:
        raise ValueError(f"Annotation file is empty: {path}")

    root_path = Path(root)
    parsed: list[dict[str, str]] = []
    for idx, row in enumerate(rows, start=1):
        image_path = str(row.get("image_path", "")).strip()
        label = str(row.get("label", "")).strip()
        if not image_path:
            raise ValueError(f"Missing image_path at row {idx} in {path}")
        if not label:
            raise ValueError(f"Missing label at row {idx} in {path}")
        full_image_path = root_path / image_path
        if not full_image_path.exists():
            raise FileNotFoundError(f"Image file not found at row {idx}: {full_image_path}")
        parsed.append({"image_path": image_path, "label": label})
    return parsed


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV annotation file has no header: {path}")
        required = {"image_path", "label"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV annotation file missing fields {sorted(missing)}: {path}")
        return [dict(row) for row in reader]


def _read_txt(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if not lines:
        return []

    header = [part.strip() for part in lines[0].replace(",", " ").split()]
    if "image_path" in header and "label" in header:
        image_idx = header.index("image_path")
        label_idx = header.index("label")
        data_lines = lines[1:]
    else:
        image_idx, label_idx = 0, 1
        data_lines = lines

    rows: list[dict[str, str]] = []
    for line_no, line in enumerate(data_lines, start=2 if data_lines is not lines else 1):
        parts = [part.strip() for part in line.replace(",", " ").split()]
        if len(parts) <= max(image_idx, label_idx):
            raise ValueError(f"TXT annotation row {line_no} must contain image_path and label: {path}")
        rows.append({"image_path": parts[image_idx], "label": parts[label_idx]})
    return rows
