import os
import numpy as np
import pandas as pd
import librosa

# 数据集路径
DATASET_PATH = "UrbanSound8K"
CSV_PATH = os.path.join(
    DATASET_PATH, "metadata", "UrbanSound8K.csv"
)

# 音频处理参数
SAMPLE_RATE = 22050
DURATION = 4
N_MELS = 64
N_FFT = 2048
HOP_LENGTH = 512

# 读取全部音频标签
metadata = pd.read_csv(CSV_PATH)

features = []
labels = []
folds = []

print("数据集样本总数：", len(metadata))
print("开始提取全部音频的 Log-Mel 特征……")
print("处理时间可能较长，请耐心等待。")

# 逐条读取音频并提取特征
for i, row in metadata.iterrows():

    audio_path = os.path.join(
        DATASET_PATH,
        "audio",
        f"fold{row['fold']}",
        row["slice_file_name"]
    )

    # 统一为22050Hz单声道
    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # 统一为4秒长度
    target_length = SAMPLE_RATE * DURATION

    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )
    else:
        audio = audio[:target_length]

    # 提取Mel频谱
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    # 转换为对数分贝表示
    log_mel = librosa.power_to_db(
        mel_spec,
        ref=np.max
    )

    features.append(log_mel.astype(np.float32))
    labels.append(int(row["classID"]))
    folds.append(int(row["fold"]))

    # 显示处理进度
    if (i + 1) % 500 == 0 or i + 1 == len(metadata):
        print(f"已处理：{i + 1}/{len(metadata)}")

# 转换成NumPy数组
X = np.asarray(features, dtype=np.float32)
y = np.asarray(labels, dtype=np.int64)
fold_ids = np.asarray(folds, dtype=np.int64)

# 保存全部特征、类别标签和Fold编号
np.save("X_features_all.npy", X)
np.save("y_labels_all.npy", y)
np.save("folds_all.npy", fold_ids)

print("\n全部特征提取完成！")
print("特征形状：", X.shape)
print("标签形状：", y.shape)
print("Fold编号形状：", fold_ids.shape)
print("类别编号：", np.unique(y))
print("特征文件、标签文件和Fold文件均已保存。")
