import argparse
from ultralytics import YOLO
from config import (
    DATA_YAML,
    MODEL,
    PROJECT,
    NAME,
    IMGSZ,
    EPOCHS,
    BATCH,
    WORKERS,
    PATIENCE,
    LR0,
    LRSCHED,
    DEVICE,
    AMP,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--data", default=str(DATA_YAML))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=WORKERS,
        patience=PATIENCE,
        amp=AMP,
        lr0=LR0,
        cos_lr=(LRSCHED == "cosine"),
        resume=args.resume,
        # TIPs de memoria: bajá batch si te quedás corto; opcionalmente usa imgsz=512
        # o activa half precision en export/inferencia (en train ya usa AMP si AMP=True).
    )
    print(results)


if __name__ == "__main__":
    main()
