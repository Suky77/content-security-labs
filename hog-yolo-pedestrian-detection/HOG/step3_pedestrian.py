import cv2
from pathlib import Path

# 1. 读取原始图片
BASE_DIR = Path(__file__).resolve().parent
img = cv2.imread(str(BASE_DIR / "test.jpg"))

if img is None:
    print("图片读取失败，请检查 test.jpg 是否存在")
    raise SystemExit

print("原始图片尺寸：", img.shape)

# 2. 创建 HOG 行人检测器
hog = cv2.HOGDescriptor()

# 使用 OpenCV 自带的预训练 SVM 行人检测器
hog.setSVMDetector(
    cv2.HOGDescriptor_getDefaultPeopleDetector()
)

# 3. 在整张图片上进行多尺度行人检测
boxes, weights = hog.detectMultiScale(
    img,
    winStride=(4, 4),
    padding=(12, 12),
    scale=1.03
)

# 4. 绘制检测框
for (x, y, w, h), confidence in zip(boxes, weights):
    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        img,
        f"{float(confidence):.2f}",
        (x, max(y - 5, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1
    )

# 5. 输出检测结果
print("检测到的行人数：", len(boxes))

cv2.imwrite(str(BASE_DIR / "result.jpg"), img)
print("检测结果已保存为 result.jpg")

# 6. 显示结果
cv2.imshow("HOG + SVM Pedestrian Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
