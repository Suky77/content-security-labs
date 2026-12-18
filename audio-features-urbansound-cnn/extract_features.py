
import os
import numpy as np
import pandas as pd
import librosa

# 数据集路径
DATASET_PATH = "UrbanSound8K"

# 标签文件路径
CSV_PATH = os.path.join(
    DATASET_PATH, "metadata", "UrbanSound8K.csv"
)

# 暂时只处理200条音频，用于检查流程
NUM_SAMPLES = 200

# 音频统一采样率
SAMPLE_RATE = 22050

# Mel滤波器数量
N_MELS = 64

# 每段音频统一处理成4秒
DURATION = 4

# 读取标签
metadata = pd.read_csv(CSV_PATH)
metadata = metadata.head(NUM_SAMPLES)

features = []
labels = []

print("开始提取 Log-Mel 频谱特征……")

for index, row in metadata.iterrows():

    # 根据fold编号和文件名找到音频
    audio_path = os.path.join(
        DATASET_PATH,
        "audio",
        f"fold{row['fold']}",
        row["slice_file_name"]
    )

    # 统一采样率，并转换为单声道
    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # 统一音频长度为4秒
    target_length = SAMPLE_RATE * DURATION

    if len(audio) < target_length:
        # 不足4秒时，在末尾补零
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )
    else:
        # 超过4秒时，截取前4秒
        audio = audio[:target_length]

    # 提取Mel频谱
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=2048,
        hop_length=512,
        n_mels=N_MELS
    )

    # 转换为对数尺度，方便表示能量差异
    log_mel = librosa.power_to_db(
        mel_spec,
        ref=np.max
    )

    # 保存特征和对应的类别编号
    features.append(log_mel)
    labels.append(int(row["classID"]))

    # 每处理50条提示一次
    if (index + 1) % 50 == 0:
        print(f"已处理 {index + 1}/{len(metadata)} 条")

# 转换为NumPy数组
X = np.array(features, dtype=np.float32)
y = np.array(labels, dtype=np.int64)

# 保存临时特征文件，供后续模型使用
np.save("X_features_test.npy", X)
np.save("y_labels_test.npy", y)

print("\n特征提取完成！")
print("特征数组形状：", X.shape)
print("标签数组形状：", y.shape)
print("类别编号：", np.unique(y))
print("特征文件已保存。")
