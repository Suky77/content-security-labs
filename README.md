# 内容安全课程实验归档

本仓库归档六组内容安全课程实验的源码、说明、报告和保留的结果样例。各组彼此独立，具体范围、环境和缺口以各目录 README 为准；这些材料是课程实验证据，不是通用内容审核或取证产品。

## 实验索引

| 目录 | 完成的实验 | 复现状态 |
|---|---|---|
| [image-adversarial-mnist](image-adversarial-mnist/README.md) | MNIST/LeNet 基准、FGSM、PGD、FGSM 对抗训练与防御比较 | 脚本、报告和对比图随包；可从公开 MNIST 重训，详见目录说明 |
| [face-deepfake-forensics](face-deepfake-forensics/README.md) | dlib 68 点、DeepFace 属性分析、dlib 换脸、Face X-Ray 单图检测 | 样例、源码和日志随包；dlib/检测权重及 FaceForensics++ 未随包 |
| [audio-features-urbansound-cnn](audio-features-urbansound-cnn/README.md) | 雨声时频/MFCC 可视化；UrbanSound8K 十类 CNN | 实验一可复跑；实验二需自行取得数据集，权重/中间件未随包 |
| [hog-yolo-pedestrian-detection](hog-yolo-pedestrian-detection/README.md) | HOG + SVM；YOLO11n 在 Penn-Fudan 上微调 | HOG 可复跑；YOLO 完整训练需数据和权重 |
| [gpt2-text-generation-detection](gpt2-text-generation-detection/README.md) | GPT-2 生成、解码参数比较、注意力分析；RoBERTa 检测器的样例检测和长度实验 | 生成/分析需 GPT-2 缓存；检测器权重与仓库未随包，且无训练代码 |
| [four-modality-content-authenticity](four-modality-content-authenticity/README.md) | 文本、图像、视频、音频四条独立的单模态真实性辅助检测 | 源码、小型模型头、演示和测试随包；三类大权重需另备缓存 |

其中 `four-modality-content-authenticity` 按输入模态独立路由，一次只调用一个检测器，不做跨模态联合判断；它也不是通用 AI 伪造检测器，不能把原数据集成绩外推到任意输入。

## 目录名映射

整理前的名称只在此保留，便于对照旧报告或提交记录；当前文档和命令已使用新名称。

| 原名 | 现名 |
|---|---|
| `exp3` | `image-adversarial-mnist` |
| `exp4` | `face-deepfake-forensics` |
| `AudioExperiment` | `audio-features-urbansound-cnn` |
| `ImageProcessingLab` | `hog-yolo-pedestrian-detection` |
| `TextGenerationLab` | `gpt2-text-generation-detection` |
| `FinalLab` | `four-modality-content-authenticity` |

## 环境与数据约定

- 2026-12 归档复验的主环境为 Windows、Python 3.13.9；各实验 `requirements.txt` 记录已核对版本。Face X-Ray 的旧 PyTorch 环境单独使用 Python 3.8.20，见其复现指南。
- UrbanSound8K、Penn-Fudan、FaceForensics++ 等大数据集以及 GPT-2、CLIP、wav2vec2、Face X-Ray 等大权重不随仓库分发；各 README 给出官方来源、目录位置和/或取得方法。不要使用失效内网链接或来源不明的安装包。
- 随包数值有两种口径：**原实验记录**和**本次归档实际复验**。没有权重、原始日志或重跑记录支撑的数值只在目录中明确标作原记录，不升级为已复验结论。GPU 随机性、库版本和采样参数会影响精确复现；不对不同环境下的逐位一致作保证。
- 最终检测项目自带演示文件只验证运行链路，不是准确率评测数据；其详细适用范围、历史折外指标和人为复核要求见工程交付说明。

## 归档与隐私

- 实验报告不随本归档提交或上传。已清除本地工具配置、本机绝对路径和内网下载地址；Face X-Ray 日志只替换了路径，判定与数值未改。
- 样例中的人脸、声音及换脸媒体仅用于课程实验，不得据此识别个人、冒充或用于其他授权范围外的用途。更严格的分发场景应替换为有明确授权的样例。
- 本仓库不包含可确认的 API 密钥、口令或私钥；若日后加入凭据，应先轮换并移出版本控制，而不是只删除当前文件。
