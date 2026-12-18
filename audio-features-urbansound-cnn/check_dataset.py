
import os
import pandas as pd

# 数据集根目录：根据你的实际存放位置修改
DATASET_PATH = "UrbanSound8K"

# CSV 标签文件路径
CSV_PATH = os.path.join(
    DATASET_PATH, "metadata", "UrbanSound8K.csv"
)

# 检查标签文件是否存在
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"找不到标签文件：{CSV_PATH}，请检查数据集路径"
    )

# 读取 CSV 文件
metadata = pd.read_csv(CSV_PATH)

# 查看数据集的基本信息
print("CSV 文件读取成功！")
print("数据记录数量：", len(metadata))
print("字段名称：", metadata.columns.tolist())

# 查看十个类别及其样本数量
print("\n各类别的样本数量：")
print(metadata["class"].value_counts().sort_index())

# 检查 fold 文件夹
print("\nFold 文件夹检查：")
for i in range(1, 11):
    fold_path = os.path.join(
        DATASET_PATH, "audio", f"fold{i}"
    )
    print(f"fold{i}：", "存在" if os.path.isdir(fold_path) else "不存在")

# 随机展示几条标签记录
print("\n前五条记录：")
print(metadata[["slice_file_name", "fold", "classID", "class"]].head())
