# models 目录说明

本目录只保留最终四条单模态线需要的模型头与策略，不包含大权重文件。

| 随包文件 | 用途 |
|---|---|
| `p2/text_model.joblib` | 文本主方案的三路头；基线只使用其中 TF-IDF 子头 |
| `p2/image_model.joblib` | 图像主方案的取证、CLIP 两个头；基线只用取证头 |
| `p3/video_model.joblib` | 视频 P3 主方案与 CLIP 基线的线性头 |
| `p3/fusion_policy.json` | 视频主方案的三路融合权重与截距 |
| `p3/audio_model.joblib` | 音频 wav2vec 主方案与 DSP 基线的线性头 |
| `p3/text_calibrator.joblib` | 仅文本主方案使用的原温度校准器 |

- 文本主方案使用 `models/hf_cache/` 或用户标准 Hugging Face 缓存中的 `gpt2`。
- 图像、视频主方案使用同一缓存中的 `openai/clip-vit-base-patch32`。
- 音频主方案使用 `facebook/wav2vec2-base`；优先 `models/p3/wav2vec2-base/`，否则使用标准缓存。本机权重在用户缓存中，SHA256 为 `3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21`。
- 大权重不随包、不复制；未随包文件的历史旧模型不在交付范围内。
- 完整自动路由默认 `auto`；每个模态的 `*_baseline` 仅用于内部对照；`dummy` 只用于测试，无检测意义。
