from __future__ import annotations

import argparse

from eflow import Classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate an Eflow classifier")
    parser.add_argument(
        "--data",
        required=True,
        help="数据集根目录或数据配置 YAML 路径；验证集 image_path 相对此根目录解析。",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="待验证权重路径，例如 outputs/efficientnet_b0/best.pt；权重需包含类别映射和预处理元信息。",
    )
    parser.add_argument(
        "--split",
        default="val",
        help="要验证的数据划分名称，支持 val 或 test 等数据配置中存在的 split；默认: val。",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="验证 batch size；默认: 32。")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader 工作进程数；默认: 0。")
    parser.add_argument("--device", help="验证设备，例如 cpu、cuda、cuda:0；未提供时自动选择可用设备。")
    parser.add_argument("--output-dir", help="验证结果输出目录；提供后保存 metrics.json 和混淆矩阵图片。")
    parser.add_argument(
        "--no-confusion",
        action="store_true",
        help="不保存混淆矩阵图片；默认会在 output-dir 中保存 confusion_matrix.png。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = Classifier(weights=args.weights, device=args.device)
    result = model.val(
        data=args.data,
        weights=args.weights,
        split=args.split,
        batch_size=args.batch_size,
        workers=args.workers,
        device=args.device,
        output_dir=args.output_dir,
        save_confusion=not args.no_confusion,
    )
    print(result)


if __name__ == "__main__":
    main()
