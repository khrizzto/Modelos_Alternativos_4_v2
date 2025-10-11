from pathlib import Path

# Ruta a tu data.yaml (formato YOLO: train/val/test, nc, names)
DATA_YAML = Path("data/data.yaml")

# Directorio de resultados (Ultralytics crea runs/detect/trainX, pero lo podés fijar)
PROJECT = "runs_yolo12"
NAME = "exp"

# Modelo base (arrancá con n/s; cambiá a m si tu VRAM lo permite)
MODEL = "yolo12s.pt"  # "yolo12n.pt" / "yolo12s.pt" / "yolo12m.pt" ...

# Hiperparámetros comunes
IMGSZ = 640
EPOCHS = 100
BATCH = 8  # subí a 16 si te da la VRAM
WORKERS = 4
PATIENCE = 30
LR0 = 0.01
LRSCHED = "cosine"  # "cosine" o "linear"

# Dispositivo: "cuda", "mps" (Apple Silicon), o "cpu"
DEVICE = "cuda"

# Opcionales
AMP = True  # mixed precision
AUG = True  # data augmentation por defecto
