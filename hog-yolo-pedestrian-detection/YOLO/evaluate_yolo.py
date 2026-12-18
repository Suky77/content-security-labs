from pathlib import Path
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def main():
    model_path = (
        ROOT
        / "runs"
        / "detect"
        / "pennfudan_yolo11n"
        / "weights"
        / "best.pt"
    )
    data_path = (
        ROOT
        / "dataset"
        / "pennfudan_yolo"
        / "data.yaml"
    )

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        split="test",
        imgsz=640,
        workers=0,
        plots=True,
        project=str(ROOT / "runs" / "detect"),
        name="pennfudan_test",
    )

    print(f"Precision：{metrics.box.mp:.4f}")
    print(f"Recall：{metrics.box.mr:.4f}")
    print(f"mAP50：{metrics.box.map50:.4f}")
    print(f"mAP50-95：{metrics.box.map:.4f}")


if __name__ == "__main__":
    main()