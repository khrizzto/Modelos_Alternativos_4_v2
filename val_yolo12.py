import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", required=True, help="ruta al .pt entrenado (best.pt)"
    )
    parser.add_argument("--data", required=True, help="data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device)
    print(metrics)  # mAP50-95, precisión, recall, etc.


if __name__ == "__main__":
    main()
