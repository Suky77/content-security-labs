import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# 1. 读取原始图片
BASE_DIR = Path(__file__).resolve().parent
img = cv2.imread(str(BASE_DIR / "test.jpg"))

if img is None:
    print("图片读取失败，请检查 test.jpg")
    raise SystemExit

# 2. 转换为灰度图
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

print("原始图片尺寸：", img.shape)

# 3. 从原图中截取一个 128×256 的区域
# OpenCV中数组的顺序是 [高度, 宽度]
window = gray[128:384, 456:584]

# 检查窗口大小
if window.shape != (256, 128):
    print("截取区域不足 128×256，请检查原图尺寸")
    raise SystemExit

print("HOG检测窗口尺寸：", window.shape)

# 4. 创建 HOG 特征提取器
hog = cv2.HOGDescriptor(
    _winSize=(128, 256),
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9
)

# 5. 对这个 128×256 窗口提取 HOG 特征
features = hog.compute(window)

print("HOG特征向量形状：", features.shape)
print("HOG特征数量：", features.size)

print("前20个HOG特征值：")
print(features[:20].flatten())

# 6. 显示这个检测窗口
plt.figure(figsize=(5, 7))
plt.imshow(window, cmap="gray")
plt.title("128 × 256 HOG Window")
plt.axis("off")
plt.savefig(BASE_DIR / "HOGWindow.png", bbox_inches="tight")
plt.show()
