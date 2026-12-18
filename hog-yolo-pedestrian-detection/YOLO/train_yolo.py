from pathlib import Path
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data=str(ROOT / "dataset" / "pennfudan_yolo" / "data.yaml"),
        epochs=50,
        imgsz=640,
        batch=8,
        patience=10,
        workers=0,
        project=str(ROOT / "runs" / "detect"),
        name="pennfudan_yolo11n",
    )


if __name__ == "__main__":
    main()