# Dataset Format

Eflow expects annotation files with `image_path` and `label` columns.

```csv
image_path,label
images/cat_001.jpg,cat
images/dog_001.jpg,dog
```

Rules:

- `image_path` is relative to the dataset root.
- Labels may be strings or integers.
- Training, validation, and inference must share one stable class order.
- Missing annotation files, required fields, images, or labels raise errors.
