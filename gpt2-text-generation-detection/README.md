# GPT-2 文本生成、注意力分析与 AI 文本检测

四个连续任务：GPT-2 基线生成、解码参数对比与统计、GPT-2 注意力分析，以及用 GPT-2 Output Detector（RoBERTa）做样例检测并观察文本长度的影响。

## 随包内容与边界

- 随包：四个任务的脚本、生成的文本、统计 JSON、可视化图和检测结果；实验报告不随归档提交或上传。
- 随包结果对应原始运行；当前没有检测器的训练代码，`task4_detector.py` 只加载外部已训练 checkpoint 做推理。
- 未随包：GPT-2 及 RoBERTa 的大权重（GPT-2 可自动下载，也可用本地 Hugging Face 缓存）、原版 `gpt-2-output-dataset` 仓库、`detector-base.pt` 和 `roberta-base/` 文件。因此任务一至三可准备缓存后复跑；任务四需另备检测器文件，不能只靠本目录复现。
- 生成和检测会受 GPU、软件版本和随机采样影响；固定种子只保证配置可追溯，不保证跨环境逐字一致。

## 环境

2026-12 归档复验环境为 Windows、Python 3.13.9，依赖见 `requirements.txt`。脚本中的 `device=0` 需要可用的 CUDA；没有 GPU 时应改用 CPU。以下命令均在本目录执行。

```powershell
python -m pip install -r requirements.txt
```

任务一、二、三和准备长文本需要标准 Hugging Face 缓存中的 `gpt2`。可先联网下载一次：

```powershell
python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; AutoModelForCausalLM.from_pretrained('gpt2'); AutoTokenizer.from_pretrained('gpt2')"
```

## 运行顺序与产物

```powershell
python task1_generate.py          # task1_result.txt
python task2_parameters.py        # task2_baseline / temperature_* / top_k_3 / top_p_075.txt
python task2_text_stats.py        # task2_stats.json、task2_parameter_comparison.png
python task3_attention_analysis.py # attention_stats.json、attention_layer_stats.png、attention_heatmaps.png
```

- 任务一使用 GPT-2 默认贪心生成；任务是给出基线样本，不代表内容真实性标签。
- 任务二固定同一提示，对温度、Top-k、Top-p 做五组对照；统计脚本计算字符/token 数、TTR、distinct-2、rep-3 和 GPT-2 平均 NLL，并绘图。生成脚本每组重置种子 42，但跨版本结果仍可能不同。
- 任务三加载 GPT-2 注意力，输出层均值和代表性层的注意力热图。

### 任务四：外部检测器与长度实验

先按 [openai/gpt-2-output-dataset](https://github.com/openai/gpt-2-output-dataset) 的说明取得预训练检测器，并放在本目录下。脚本要求：

```text
gpt-2-output-dataset/
├── detector-base.pt       # 检测器 checkpoint，供 torch.load 读取
├── roberta-base/          # 本地 RoBERTa 配置、词表与权重
├── README.md
├── detection.md
└── detector/README.md
```

后三个 Markdown 是实验使用的三篇“人类撰写”对照文本，也须是原仓库文件。任务四在脚本内强制离线读本地文件。

```powershell
python task4_prepare_texts.py     # 5 个固定种子生成的 task4_fake_long_*.txt
python task4_detector.py          # task4_length_results.json、task4_detection_results.json
                                  # task4_length_curve.png、task4_results.txt
```

`task4_prepare_texts.py` 使用 5 个提示和种子 100–104 生成约 400–450 个新 token 的伪造长文本。检测脚本以 `[bos] + tokens + [eos]` 调用二分类检测器（0=fake，1=real），比较样本并在 5–400 token 截断长度上统计；结果是这场小规模课程实验的观察，不是对所有 GPT-2 文本或检测器的准确率承诺。
