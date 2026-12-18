import os
import pandas as pd
import librosa

# 数据集根目录
DATASET_PATH = "UrbanSound8K"

# 读取数据集标签
CSV_PATH = os.path.join(
    DATASET_PATH, "metadata", "UrbanSound8K.csv"
)
metadata = pd.read_csv(CSV_PATH)

# 检查标签中记录的音频文件是否真实存在
missing_files = []

for _, row in metadata.iterrows():
    # 每条记录通过 fold 编号确定所在文件夹
    audio_path = os.path.join(
        DATASET_PATH,
        "audio",
        f"fold{row['fold']}",
        row["slice_file_name"]
    )

    if not os.path.isfile(audio_path):
        missing_files.append(audio_path)

print("标签记录总数：", len(metadata))
print("缺失音频文件数：", len(missing_files))

# 尝试读取一段真实音频
if len(missing_files) == 0:
    sample_row = metadata.iloc[0]

    sample_path = os.path.join(
        DATASET_PATH,
        "audio",
        f"fold{sample_row['fold']}",
        sample_row["slice_file_name"]
    )

    audio, sr = librosa.load(
        sample_path,
        sr=22050,
        mono=True
    )

    print("\n音频读取成功！")
    print("文件名：", sample_row["slice_file_name"])
    print("真实类别：", sample_row["class"])
    print("采样率：", sr)
    print("音频时长：", round(len(audio) / sr, 3), "秒")
else:
    print("缺失文件示例：")
    print(missing_files[:5])