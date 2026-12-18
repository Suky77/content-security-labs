# 最终项目结构

```text
four-modality-content-authenticity/
├─ README.md                 使用说明、适用范围与最终方案
├─ 工程交付说明.md           四模态最终交付说明与性能口径
├─ requirements.txt          最终运行依赖
├─ app/
│  ├─ __init__.py
│  └─ cli.py                 analyze / batch / selftest；默认 auto 路由
├─ core/                     契约、输入适配、校准、决策、注册表、证据流水线、通用融合
├─ detectors/
│  ├─ __init__.py            auto 懒加载注册表 + 显式模式
│  ├─ text_tfidf.py          文本基线
│  ├─ text_enhanced.py       英文文本主方案
│  ├─ image_primary.py       图像主方案
│  ├─ image_forensic.py      图像基线
│  ├─ video_primary.py       视频主方案 + 视频基线
│  ├─ audio_primary.py       音频主方案 + 音频基线
│  └─ dummy*.py              仅测试占位
├─ evidence/                 信号、证据摘要、报告写入磁盘
├─ stages/p2/                文本/图像特征与文本解释证据（运行所需部分）
├─ stages/p3/                音频/视频特征与推理（运行所需部分）
├─ eval/metrics.py           最终测试所需指标纯函数
├─ models/                   小型模型头、融合策略、文本温度校准器；不含大权重
├─ data/demo/                P0 演示文件（无可靠性能标签）
├─ tests/                    最终 75 项回归
├─ requirements.txt
└─ 工程交付说明.md
```

最终运行链只包含上列内容。历史四模态实验、P4–P7 分支、旧 `legacy` 模式、旧校准器、Face X‑Ray、旧报告材料不在最终系统包中；它们只留在原开发工作区作为研究归档，不参与运行与交付。
