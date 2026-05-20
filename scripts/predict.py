from __future__ import annotations

import argparse

from eflow import Classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Eflow prediction")
    parser.add_argument(
        "--source",
        required=True,
        help="待推理图片路径或图片目录；目录模式会递归查找 jpg、jpeg、png、bmp、webp。",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="推理权重路径，例如 outputs/efficientnet_b0/best.pt；权重需包含类别映射和预处理元信息。",
    )
    parser.add_argument("--topk", type=int, default=5, help="返回置信度最高的前 K 个类别；默认: 5。")
    parser.add_argument("--device", help="推理设备，例如 cpu、cuda、cuda:0；未提供时自动选择可用设备。")
    parser.add_argument("--save", help="预测结果保存路径，仅支持 .json 或 .csv；不提供则只打印返回结果。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = Classifier(weights=args.weights, device=args.device)
    result = model.predict(
        source=args.source,
        weights=args.weights,
        topk=args.topk,
        device=args.device,
        save=args.save,
    )
    print(result)


if __name__ == "__main__":
    main()
