from eflow import Classifier


def main():
    model = Classifier("efficientnet_b0", pretrained=False, num_classes=2)
    print(model)


if __name__ == "__main__":
    main()
