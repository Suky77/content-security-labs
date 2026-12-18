from ultralytics import YOLO
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
image_path = ROOT.parent / "HOG" / "test.jpg"
image = cv2.imread(str(image_path))

if image is None:
    raise SystemExit(f"图片读取失败：{image_path.resolve()}")

print("图片尺寸：", image.shape)

# 加载 COCO 预训练的轻量模型；首次运行会下载权重文件
model = YOLO("yolo11n.pt")

# 从模型类别表里查出 person 对应的类别编号
person_id = next(
    class_id
    for class_id, name in model.names.items()
    if name == "person"
)
print("person 的类别编号：", person_id)

# 只检测 person，过滤掉汽车、自行车等其他类别
results = model.predict(
    source=image,
    classes=[person_id],
    conf=0.25,
    verbose=False,
)

result = results[0]
print("检测到的行人数：", len(result.boxes))

annotated = image.copy()

# 每个框的坐标顺序是：左上角 x、左上角 y、右下角 x、右下角 y
boxes = result.boxes.xyxy.cpu().numpy()
confidences = result.boxes.conf.cpu().numpy()

for index, (box, confidence) in enumerate(
    zip(boxes, confidences),
    start=1,
):
    x1, y1, x2, y2 = map(int, box)

    print(
        f"行人{index}："
        f"置信度={confidence:.2f}，"
        f"边界框=({x1}, {y1}, {x2}, {y2})"
    )

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2,
    )

    label = f"person {confidence:.2f}"
    cv2.putText(
        annotated,
        label,
        (x1, max(y1 - 8, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

output_path = ROOT / "result_yolo.jpg"
cv2.imwrite(output_path, annotated)
print("检测结果已保存：", output_path)
