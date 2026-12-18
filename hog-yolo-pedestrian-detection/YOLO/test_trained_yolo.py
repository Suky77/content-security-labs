from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
image_path = ROOT.parent / "HOG" / "test.jpg"
model_path = (
    ROOT
    / "runs"
    / "detect"
    / "pennfudan_yolo11n"
    / "weights"
    / "best.pt"
)

image = cv2.imread(str(image_path))
if image is None:
    raise SystemExit(f"图片读取失败：{image_path}")

model = YOLO(str(model_path))
result = model.predict(
    source=image,
    classes=[0],
    conf=0.25,
    verbose=False,
)[0]

annotated = image.copy()
boxes = result.boxes.xyxy.cpu().numpy()
confidences = result.boxes.conf.cpu().numpy()

for box, confidence in zip(boxes, confidences):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        annotated,
        f"person {confidence:.2f}",
        (x1, max(y1 - 8, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

output_path = ROOT / "result_custom_yolo.jpg"
cv2.imwrite(str(output_path), annotated)

print("检测到的行人数：", len(boxes))
print("结果图片：", output_path)