import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument(
        "--format",
        default="onnx",
        choices=["onnx", "torchscript", "engine", "openvino", "coreml"],
    )
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.weights)
    out = model.export(format=args.format, half=args.half)
    print(out)


if __name__ == "__main__":
    main()
