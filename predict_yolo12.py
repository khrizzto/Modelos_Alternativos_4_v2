import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="imagen/video/carpeta/*.jpg")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--save_txt", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        device=args.device,
        conf=args.conf,
        save=args.save,
        save_txt=args.save_txt,
    )
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
