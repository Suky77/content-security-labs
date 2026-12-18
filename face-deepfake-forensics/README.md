# 人脸关键点、属性分析、传统换脸与 Face X-Ray 检测

本目录按课程实验顺序覆盖四个任务：dlib 68 点关键点、DeepFace 年龄/情绪属性、dlib 关键点驱动的传统换脸，以及用 Face X-Ray 对单张图做辅助伪造判断。它是课程复现实验，不是可用的人脸身份识别或取证系统。

## 随包内容与边界

| 内容 | 位置 / 状态 |
|---|---|
| 任务 1–4 的主脚本 | `task1_landmarks.py`、`task2_emotion.py`、`index.py`、`detect_single.py` |
| Face X-Ray 实现 | `1-Face-X-Ray/`，来自公开上游仓库，保留其原始 README 与依赖清单 |
| 样例媒体与结果 | 两张换脸素材、`chunzhi.mp4`、`output.jpg`、`demo_fake.jpg`；根目录及 `demo_fake/` 下的 X-Ray 图与日志 |

**未随包：** 约 95 MB 的 dlib 68 点模型、约 156 MB 的 Face X-Ray 权重、HRNet 初始化权重及 FaceForensics++ 数据、检测器训练产物。因而任务 1–3 可在补齐 dlib 模型、摄像头或样例视频后重跑；任务 4 目前只能核对随包日志与图片，原始推理需另备权重后才能复验。原日志记录：`output.jpg` 判为 REAL（fake=0.204867），`demo_fake.jpg` 判为 FAKE（fake=0.851654）；这些是原运行结果，不是本归档重新计算的准确率。两份日志仅把本机绝对路径改为相对路径，判定和数值未改。

样例含真实人物面部和换脸合成图，只用于本课程实验，不用于身份判断、冒充或再次传播换脸内容。人脸属性/情绪预测只是模型输出，不是对个人的事实判断。

## 目录

```text
face-deepfake-forensics/
├── task1_landmarks.py           # 摄像头/视频：68 点与边框
├── task2_emotion.py             # 在任务 1 上每 10 帧做一次年龄/情绪分析
├── index.py                     # 目标图 + 源脸图 → output.jpg
├── detect_single.py             # Face X-Ray 单图推理，写 X-Ray/叠加图与日志
├── chunzhi.mp4、liushishi.jpg、liuyifei.jpeg、output.jpg、demo_fake.jpg
├── result_xray.jpg、result_log.txt
├── demo_fake/                   # 另一案例的 result_xray、overlay 与日志
├── 复现指南.md                  # Face X-Ray 环境、参数和输出核对
└── 1-Face-X-Ray/                # 上游实现；不要把它当作本课程独立重写的训练代码
```

## 环境

- **任务 1–3（原实验环境）：** Windows、Python 3.13.9。原 README 的安装命令为 `python -m pip install opencv-python==4.11.0.86 dlib-bin numpy deepface`。首次运行 DeepFace 可能需要联网下载其模型；无摄像头时可用样例视频，或自行准备合法输入。
- **任务 4（独立环境）：** 原环境为 Python 3.8.20、PyTorch 2.4.1+cu121；精确创建和安装命令见 `复现指南.md`。当前目录没有这些模型时，命令会明确报缺少文件，不会生成替代结果。

## 任务 1–3

在补齐 dlib 模型并激活任务 1–3 环境后，于本目录运行：

```powershell
# 默认打开摄像头；也可传入视频文件。运行窗口按 q 退出。
python task1_landmarks.py
python task1_landmarks.py chunzhi.mp4

python task2_emotion.py
python task2_emotion.py chunzhi.mp4

# 第一个参数是目标底图，第二个参数是提供五官的源图；结果覆盖当前目录的 output.jpg
python index.py <目标底图> <源脸图>
```

任务 1 加载 `shape_predictor_68_face_landmarks.dat`，在当前目录缺失时直接报错。任务 2 每 10 帧调用一次 DeepFace，需要该 dlib 模型及 DeepFace 的首次下载。任务 3 用 68 点对齐、凸包掩膜和颜色校正完成合成，只证明传统换脸流程可运行；样例换脸结果及 `demo_fake.jpg` 是历史留存，归档未保存原命令与模型，不能据此保证任意输入的可重复性。

## 任务 4：Face X-Ray 单图检测

将自行取得的 `shape_predictor_68_face_landmarks.dat` 和 `4-best_model.pth.tar` 放到本目录，激活 `facexray` 环境。权重来源、完整参数和核对方法见 `复现指南.md`。先运行内置样例：

```powershell
python detect_single.py --image output.jpg --output-dir reproduce_output
# 或：python detect_single.py --image demo_fake.jpg --weights 4-best_model.pth.tar --output-dir reproduce_output
```

脚本先在 RGB 图像上用 dlib 取最大人脸，裁剪为 256×256，再加载 HRNet；输出 `result_xray.jpg`（256×256 灰度）、`result_xray_overlay.jpg` 和 `result_log.txt`。默认输出到本目录会覆盖原样例文件，建议使用新的 `--output-dir`。无权重、无 dlib 模型或未检测到人脸时会报错/返回非零状态。上游完整训练依赖 FaceForensics++、HRNet 初始化权重等，本包不声称已复现训练。
