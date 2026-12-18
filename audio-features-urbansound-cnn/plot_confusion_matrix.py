
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# 读取测试集混淆矩阵
cm = np.loadtxt(
    ROOT / "confusion_matrix.csv",
    delimiter=",",
    dtype=int
)

# 读取类别名称，确保顺序与classID一致
metadata = pd.read_csv(
    ROOT / "UrbanSound8K/metadata/UrbanSound8K.csv"
)

class_names = (
    metadata[["classID", "class"]]
    .drop_duplicates()
    .sort_values("classID")["class"]
    .tolist()
)

# 设置中文或英文显示环境时，可按实际字体调整
plt.figure(figsize=(11, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.title("CNN Confusion Matrix on UrbanSound8K Test Set")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

# 保存高分辨率图片，供实验报告使用
plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("混淆矩阵图已保存为 confusion_matrix.png")
