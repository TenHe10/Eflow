from __future__ import annotations

import argparse

from eflow import Classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an Eflow classifier")
    parser.add_argument(
        "--data",
        required=True,
        help="数据集根目录或数据配置 YAML 路径；目录模式默认查找 train.csv、val.csv。",
    )
    parser.add_argument(
        "--model",
        default="efficientnet_b0",
        help="timm 模型名称，例如 efficientnet_b0、efficientnet_b1；默认: efficientnet_b0。",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        required=True,
        help="分类类别数量，必须与训练数据的类别数一致。",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="启用 ImageNet 等预训练权重初始化模型；默认不启用。",
    )
    parser.add_argument("--epochs", type=int, help="训练轮次；未提供时使用配置文件中的 train.epochs。")
    parser.add_argument("--batch-size", type=int, help="训练和验证 batch size；未提供时使用配置文件中的 train.batch_size。")
    parser.add_argument("--lr", type=float, help="初始学习率；未提供时使用配置文件中的 train.lr。")
    parser.add_argument("--device", help="训练设备，例如 cpu、cuda、cuda:0；未提供时自动选择可用设备。")
    parser.add_argument("--seed", type=int, help="随机种子；用于复现实验。")
    parser.add_argument("--workers", type=int, help="DataLoader 工作进程数；0 表示主进程加载数据。")
    parser.add_argument("--optimizer", help="优化器类型：adamw、adam、sgd；未提供时使用配置文件。")
    parser.add_argument("--output-dir", help="训练产物输出根目录；会在其中创建 run 目录保存权重和日志。")
    parser.add_argument("--run-name", help="本次训练运行名称；默认使用模型名称。")
    parser.add_argument(
        "--config",
        default="configs/train.yaml",
        help="训练配置 YAML 路径；函数参数/命令行参数优先级高于配置文件。默认: configs/train.yaml。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = Classifier(args.model, pretrained=args.pretrained, num_classes=args.num_classes, device=args.device)
    result = model.train(
        data=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        workers=args.workers,
        optimizer=args.optimizer,
        output_dir=args.output_dir,
        run_name=args.run_name,
        config=args.config,
    )
    print(result)


if __name__ == "__main__":
    main()
