# 四模态单文件内容真实性辅助检测系统

本系统接收**一个文件**，自动识别其模态后只调用对应的一套主方案。它是课程研究和小规模自用场景的**特定公开数据域辅助检测原型**，不是通用 AI 伪造检测器、内容审核平台或法律取证工具；所有结果只作人工复核线索，不自动通过或拦截。

## 适用范围

| 模态 | 主方案支持范围 | 不保证的范围 |
|---|---|---|
| 文本 | 英文、较长、新闻/说明类文本；原 OpenTuringBench + HuffPost 数据域 | 中文等非拉丁文字、短文本、其他语言/领域或新模型文本 |
| 图像 | 一张常见静态位图；仅原 GenImage GLIDE 对照数据域 | 其他生成器（Designer、Midjourney、DALL·E、Flux 等）、局部篡改、截图转发、压缩翻拍 |
| 视频 | 单个含人脸短视频；仅原 UADFV 人脸换脸视觉域；1 fps、最多 32 帧 | 通用 AI 视频、换声、唇形同步；不分析音轨，不输出篡改类别 |
| 音频 | 单个音频文件；仅原 SecureAudio 域；16 kHz 单声道、2 s 窗、1 s 步长 | 通用语音克隆/TTS、跨语言/设备/噪声条件；不提供说话人识别或定位 |

- 域外表现已见于历史自采检查：中文文本、新生成器图像、跨域音频和 SDFVD 视频均不理想，因此不要将原域内成绩外推到任意输入。
- 所有模态都只区分“真实 / AI生成 / 存疑”，不判断暴力、色情等语义；不做跨模态联合判断。
- **评估口径：** 下表是原公开数据集固定五折的**折外历史结果**，不是用最终全量模型回测训练集，也不是对新数据的承诺。随包模型已在全部原公开样本上训练，不能再拿同批样本报准确率；同集输出只可作运行冒烟或解释示例。候选比较和校准也使用过这批折外结果，存在一定选择性乐观偏差。

## 最终方案（每模态一套主方案 + 一条内部对照基线）

| 模态 | 唯一对外主方案 | 原域折外准确率 | 仅内部对照基线 |
|---|---|---:|---|
| 文本 | `text.tfidf-style-gpt2`：原 TF-IDF + 风格 + GPT‑2 组合，配匹配温度校准 | 0.960（96/100） | `text.tfidf-lr`：纯 TF-IDF，identity |
| 图像 | `image.forensics-clip`：18 维取证与冻结 CLIP 等权平均，identity | 0.960（96/100） | `image.forensic-lr`：纯取证，identity |
| 视频 | `video.p3-fusion`：`stats + clip_prob + frame_prob` 固定 logit 融合，identity | 0.837（82/98） | `video.clip-frame`：单 CLIP 帧分支 |
| 音频 | `audio.wav2vec-linear`：冻结 wav2vec2-base 窗嵌入 + 原线性头，identity | 0.900（45/50） | `audio.dsp-lr`：DSP 统计 + 原线性头 |

- 四条主方案由默认 `auto` 入口自动分流；`*_baseline` 只能通过环境变量手动指定，仅用于内部对照，不进入自动路由，也不是第二套对外方案。
- 主方案的身份、权重和全部结论见 [工程交付说明.md](工程交付说明.md)；指标来自原实验存档，未在本轮重新训练或重算。
- 文本主方案只对文本应用温度校准；图像、视频、音频一律 identity，不再使用旧等渗校准器。视频不接 P5 Face X‑Ray，不输出“篡改”。

## 快速使用

要求 Python 3.10+；依赖版本见 [requirements.txt](requirements.txt)。

```bash
pip install -r requirements.txt

# 默认自动识别模态（一次一个文件）
python -m app.cli analyze --input data/demo/text_real.txt --format text
python -m app.cli analyze --input data/demo/image_ai.png --format json
python -m app.cli analyze --input data/demo/video_suspicious.mp4 --format json
python -m app.cli analyze --input data/demo/audio_real.wav --format json

# 批量（每个文件独立按模态路由）
python -m app.cli batch --input <目录> --out <输出目录>

# 运行回归
python -m app.cli selftest
```

显式切换（调试/对照）：`MMDET_DETECTOR_MODE` 可取 `text`、`text_baseline`、`image`、`image_baseline`、`video`、`video_baseline`、`audio`、`audio_baseline`。`dummy` 只用于测试，没有检测意义。默认不需要设置任何模式变量。

`data/demo/` 是 P0 演示文件，**没有可用于准确率评测的标签**；其中中文文本会被主方案按规则转人工复核，这是适用范围保护，不是运行错误。

## 输出与证据

- 判定：真实 / AI生成 / 存疑；文本不支持篡改判断，视频主方案不再输出篡改类。
- 所有结果 `recommended_action=人工复核`，并携带 `advisory_only`、模态域外未验证标记和告警。
- 每次分析写出 `artifacts/<sid>/` 下的 `signals.json`、`evidence.txt`、`report.json`；可用 `--out` 指定输出，`MMDET_ARTIFACTS_DIR` 指定证据根目录。
- 文本主方案额外生成 token/句式解释图（需 matplotlib）；其余模态当前输出数值证据和逐帧分数。无 Web 界面、无演示页。

## 模型与存储

- 随包仅小型模型头/策略：`models/p2/text_model.joblib`、`image_model.joblib`、`models/p3/audio_model.joblib`、`video_model.joblib`、`fusion_policy.json`、`text_calibrator.joblib`。
- 不随包分发大权重：GPT‑2（文本）、CLIP ViT‑B/32（图像、视频）、wav2vec2-base（音频）。首次运行前需将它们下载到项目内 `models/hf_cache/` 或用户标准 Hugging Face 缓存（`~/.cache/huggingface`）；归档不记录或保证某台机器的缓存状态。
- 回归共发现 **75 项**，覆盖四模态主方案/基线、自动路由懒加载、域外/短内容门控、仅人工复核和证据落盘。2026-12 归档复验为 **74 项通过、1 项按设计跳过**（未生成优化阶段产物），`selftest` 退出码 0。旧 `legacy` 模式、P5 Face X‑Ray、其他落选分支及旧校准器**不在最终运行链和交付包中**。
