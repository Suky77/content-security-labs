# HOG 与 YOLO11n 行人检测

本目录包含两个独立的行人检测实验：HOG + OpenCV 默认 SVM，以及先在 COCO 预训练权重上推理、再在 Penn-Fudan 上微调的单类 YOLO11n。两者不是同一评测集上的严格算法排名。

## 随包内容与复现范围

- 随包：两组源码、`HOG/test.jpg`、HOG 的三张结果图，以及 YOLO 的预训练基线图和微调后单图结果图。
- HOG 可直接在本目录复跑；YOLO 可执行数据检查前的基线推理，但完整训练和复验还需自行取得 Penn-Fudan 数据和训练产物。
- **未随包：** Penn-Fudan 原始数据、YOLO 预训练/微调权重、`YOLO/runs` 下的训练评估日志与指标文件。下文 0.8392/0.8883/0.9125/0.7050 是原实验记录值，不能当作已由本包重新验证的结果。

## 目录

```text
HOG/
├── test.jpg
├── step1_image.py          # 原图/灰度图，保存 Compare.png
├── step2_hog.py            # 128×256 窗口与 HOG 描述子，保存 HOGWindow.png
├── step3_pedestrian.py     # HOG+SVM 多尺度检测，保存 result.jpg
└── Compare.png、HOGWindow.png、result.jpg
YOLO/
├── yolo_pedestrian.py      # COCO 预训练 YOLO11n 的 person 类基线
├── prepare_dataset.py      # Penn-Fudan 标注转 YOLO 格式并固定划分
├── train_yolo.py           # 从 yolo11n.pt 微调
├── evaluate_yolo.py        # 加载 best.pt 在 test split 评估
├── test_trained_yolo.py    # 用 best.pt 在 HOG/test.jpg 上单图推理
├── result_yolo.jpg         # 预训练基线结果
└── result_custom_yolo.jpg  # 微调后模型的单图结果
```

## 环境

2026-12 归档复验环境为 Windows、Python 3.13.9，版本见 `requirements.txt`；模型训练可用 GPU，也可用 CPU 但更慢。

```powershell
python -m pip install -r requirements.txt
```

## 任务一：HOG + OpenCV SVM

```powershell
cd HOG
python step1_image.py
python step2_hog.py
python step3_pedestrian.py
```

前两个脚本保存图片后显示 Matplotlib 窗口；没有图形界面时可设 `MPLBACKEND=Agg`。第三个脚本使用 OpenCV 自带的行人 SVM、多尺度滑动窗口检测，写出 `result.jpg` 并打开检测窗口，需要按键结束。当前 `test.jpg` 的旧运行记录为 8 个候选框（含重叠和背景误检）；重跑以实际输出为准。

## 任务二：YOLO11n 与 Penn-Fudan 微调

### 1. 获取数据

从 [Penn-Fudan 官方页面](https://www.cis.upenn.edu/~jshi/ped_html/) 按其说明取得数据，放在：

```text
YOLO/dataset/PennFudanPed/
├── PNGImages/
└── Annotation/
```

数据仅用于本实验，不随包再分发。`prepare_dataset.py` 将标注转为检测格式，并用固定种子 42 划分；归档报告的划分为训练 118、验证 35、测试 17 张。

### 2. 运行顺序

在本目录下进入 `YOLO` 后执行。首次使用时 Ultralytics 需要下载 `yolo11n.pt`，或由使用者自行提供该权重。

```powershell
cd YOLO
python yolo_pedestrian.py      # 预训练基线，生成 result_yolo.jpg
python prepare_dataset.py      # 生成 dataset/pennfudan_yolo 与 data.yaml
python train_yolo.py           # 输出 runs/detect/pennfudan_yolo11n
python evaluate_yolo.py        # 在 test split 评估，只打印指标
python test_trained_yolo.py    # 生成 result_custom_yolo.jpg
```

训练配置为 50 轮、`imgsz=640`、`batch=8`、`patience=10`、`workers=0`，从 COCO 的 `yolo11n.pt` 初始化。评估读取 `runs/detect/pennfudan_yolo11n/weights/best.pt`；原记录为 Precision 0.8392、Recall 0.8883、mAP50 0.9125、mAP50-95 0.7050。微调后的单图结果仅用于定性观察，不能代替测试集指标。
