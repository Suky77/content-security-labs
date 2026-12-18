
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 读取一张图片
BASE_DIR = Path(__file__).resolve().parent
img = cv2.imread(str(BASE_DIR / "test.jpg"))

# 检查图片是否读取成功
if img is None:
    print("图片读取失败，请检查文件名和路径")
else:
    print("图片读取成功！")
    print("图片尺寸：", img.shape)
    print("数组类型：", img.dtype)

    # OpenCV 默认读取彩色图片时采用 BGR 通道顺序
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 转换为灰度图
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 显示原图和灰度图
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(rgb_img)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(gray_img, cmap="gray")
    plt.title("Grayscale Image")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(BASE_DIR / "Compare.png", bbox_inches="tight")
    plt.show()
