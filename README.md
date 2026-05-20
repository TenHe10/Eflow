# Eflow

EfficientNet classification training, validation, and inference framework with a compact API:

```python
from eflow import Classifier

model = Classifier("efficientnet_b0", pretrained=True, num_classes=4)
model.train(data="path/to/dataset", epochs=50, batch_size=32, lr=1e-3)
model.val(data="path/to/dataset", weights="outputs/efficientnet_b0/best.pt")
model.predict(source="path/to/images", weights="outputs/efficientnet_b0/best.pt", topk=5)
```

## Dataset

Dataset annotations must be CSV or TXT with two required fields:

```csv
image_path,label
images/a.jpg,cat
images/b.jpg,dog
```

`image_path` is resolved relative to the dataset root. Directory mode looks for `train.csv`, `val.csv`, and `test.csv`. YAML mode can explicitly define split files:

```yaml
path: /datasets/my_cls
train: annotations/train.csv
val: annotations/val.csv
names: [cat, dog]
```

## CLI

```bash
python scripts/train.py --data /datasets/my_cls --model efficientnet_b0 --num-classes 2 --epochs 10
python scripts/val.py --data /datasets/my_cls --weights outputs/efficientnet_b0/best.pt
python scripts/predict.py --source /datasets/my_cls/images --weights outputs/efficientnet_b0/best.pt --save predictions.json
```
