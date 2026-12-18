# 音频特征分析与 UrbanSound8K 环境声音分类

本目录包含两个先后独立的实验：先对一段雨声做时频分析与可视化，再在 UrbanSound8K 上训练十类环境声音分类 CNN。

## 随包内容与复现范围

| 内容 | 说明 |
|---|---|
| `rain.wav`、`audio_features.py` | 实验一输入、脚本；`results/` 中有波形、声谱图、MFCC 三张图。 |
| 数据检查、特征提取和训练脚本 | 实验二完整源码；训练输出包括特征数组、`best_audio_cnn.pth`、`confusion_matrix.csv` 和控制台分类报告。 |
| `results/confusion_matrix.png` | 原实验测试集的混淆矩阵图片。 |

**未随包：** UrbanSound8K 数据集、提取后的 `.npy` 特征、模型权重、`confusion_matrix.csv`。因此当前可直接复验实验一和“读取图片”；实验二需要先按下方说明取得数据集并完整重跑。README 曾记录的验证集 69.12%、测试集 67.86% 是原实验记录值；归档没有保留对应权重和原始评价日志，不能把它们当作已在本包复验的结果。重跑数值可能因软件版本、随机状态和设备而不同。

## 环境

2026-12 归档复验环境为 Windows、Python 3.13.9；精确依赖见 `requirements.txt`。GPU 不是必需，但 CPU 训练较慢。

```powershell
python -m pip install -r requirements.txt
```

## 实验一：雨声特征与可视化

在本目录运行：

```powershell
python audio_features.py
```

脚本保留原始采样率读取 `rain.wav`，绘制时域波形、STFT 声谱图和 13 维 MFCC；参数为 `n_fft=2048`、`hop_length=512`、`n_mfcc=13`。三张图写入 `results/waveform.png`、`results/spectrogram.png`、`results/MFCC.png`。脚本会显示绘图窗口；无图形界面时可设置 `MPLBACKEND=Agg` 后运行。随包的旧图保留为原始结果，重跑会覆盖同名文件。

## 实验二：UrbanSound8K 分类

### 1. 准备数据

从 [UrbanSound8K 官方页面](https://urbansounddataset.weebly.com/urbansound8k.html) 按页面条款取得数据。数据集共 8732 条、10 类；本实验不随包再分发音频或元数据。目录须为：

```text
UrbanSound8K/
├── audio/
│   ├── fold1/ ... fold10/
└── metadata/
    └── UrbanSound8K.csv
```

### 2. 复现顺序

仍在当前目录运行。前两步要求官方目录完整，否则脚本会报告缺失内容。

```powershell
python check_dataset.py
python check_audio_files.py

# 可选：用少量样本验证预处理流程
python extract_features.py
python check_features.py

python extract_all_features.py
python train_cnn.py
python plot_confusion_matrix.py
```

`extract_all_features.py` 将音频统一为 22050 Hz、4 秒，提取 64 通道 log-Mel 特征（`n_fft=2048`、`hop_length=512`），生成根目录下的 `X_features_all.npy`、`y_labels_all.npy`、`folds_all.npy`。`train_cnn.py` 按官方 fold 划分（1–8 训练、9 验证、10 测试），以 Adam、学习率 0.001、批大小 32、20 轮训练，保存 `best_audio_cnn.pth`、`confusion_matrix.csv`。`plot_confusion_matrix.py` 读取这两个数据文件和元数据，写出 `results/confusion_matrix.png`。

## 文件索引

| 文件 | 用途 |
|---|---|
| `audio_features.py` | 实验一的波形、声谱与 MFCC 提取和绘图 |
| `check_dataset.py`、`check_audio_files.py` | 检查目录、CSV 与音频是否齐全、可读 |
| `extract_features.py`、`check_features.py` | 小样本预处理演示与数值检查 |
| `extract_all_features.py` | 全量 log-Mel 特征提取 |
| `train_cnn.py` | 训练、验证、测试并保存模型和评价数据 |
| `plot_confusion_matrix.py` | 由 `confusion_matrix.csv` 生成混淆矩阵图 |

原始实验报告值只用于对照历史记录；只有实际重跑生成的 CSV、权重和图片才是本次复验输出。
