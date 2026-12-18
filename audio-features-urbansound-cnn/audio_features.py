
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# 1. 读取音频文件
# sr=None 表示保留音频文件原本的采样率
audio, sr = librosa.load("rain.wav", sr=None)

# 2. 计算音频时长
duration = len(audio) / sr

print("采样率：", sr, "Hz")
print("音频时长：", round(duration, 2), "秒")
print("音频采样点数量：", len(audio))

# 3. 绘制波形图
plt.figure(figsize=(12, 4))

librosa.display.waveshow(audio, sr=sr)

plt.title("Waveform of Rain Audio")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "waveform.png", bbox_inches="tight")
plt.show()

# 4. 计算短时傅里叶变换（STFT）
# n_fft=2048：每一帧进行傅里叶变换时使用的窗口长度
# hop_length=512：相邻两帧之间移动的采样点数量
D = librosa.stft(audio, n_fft=2048, hop_length=512)

# 5. 计算振幅谱，并转换为分贝单位，方便观察强弱差异
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

# 6. 绘制声谱图
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    S_db,
    sr=sr,
    hop_length=512,
    x_axis="time",
    y_axis="hz"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Spectrogram of Rain Audio")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "spectrogram.png", bbox_inches="tight")
plt.show()

# 7. 输出声谱图特征矩阵的形状
print("STFT矩阵形状：", D.shape)
print("声谱图矩阵形状：", S_db.shape)

# 8. 提取 MFCC 特征
# n_mfcc=13 表示提取 13 个 MFCC 系数
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=13,
    n_fft=2048,
    hop_length=512
)

# 9. 绘制 MFCC 特征图
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mfcc,
    sr=sr,
    hop_length=512,
    x_axis="time"
)

plt.colorbar()
plt.title("MFCC Features of Rain Audio")
plt.xlabel("Time (s)")
plt.ylabel("MFCC Coefficients")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "MFCC.png", bbox_inches="tight")
plt.show()

# 10. 输出 MFCC 矩阵形状
print("MFCC矩阵形状：", mfcc.shape)
