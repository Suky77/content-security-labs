"""GPT-2 注意力机制分析实验。

加载 HuggingFace 版 GPT-2（结构与 OpenAI 官方 GPT-2 一致，12 层 × 12 头），
对提示词做一次前向传播并取出每一层的注意力矩阵，统计：

  1. 每个位置对“前一个 token”的平均注意力（previous-token head 现象）；
  2. 每个位置对“自身”和“第一个 token”的平均注意力；
  3. 注意力分布的归一化熵（熵 / log(seq_len)），衡量注意力是集中还是分散；
  4. 若干层的平均注意力热图。

输出：attention_stats.json、attention_layer_stats.png、attention_heatmaps.png
"""

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
PROMPTS = [
    "The importance of protecting personal information in the digital age is clear.",
    "In recent years, artificial intelligence has changed the way people live and work.",
    "The rapid development of the Internet has brought both opportunities and challenges.",
    "Climate change is one of the most serious problems facing the world today.",
    "Online education has become an important part of modern education systems.",
]


def load_model():
    tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    # eager 实现才会返回完整的注意力权重矩阵
    model = AutoModel.from_pretrained(
        "gpt2", local_files_only=True, attn_implementation="eager"
    )
    model.eval()
    return model, tokenizer


def analyse_once(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt")
    ids = inputs["input_ids"]
    n = ids.shape[1]

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    stats = []
    for layer_idx, attn in enumerate(outputs.attentions):
        # attn: [1, num_heads, seq_len, seq_len]，已经过因果 mask + softmax
        attn = attn[0].float().cpu().numpy()
        num_heads = attn.shape[0]

        # 每个 head 的统计量（只统计 i>=1 的位置，排除第一个 token）
        prev_token = np.mean([attn[h, i, i - 1] for h in range(num_heads) for i in range(1, n)])
        self_attn = np.mean([attn[h, i, i] for h in range(num_heads) for i in range(n)])
        first_token = np.mean([attn[h, i, 0] for h in range(num_heads) for i in range(n)])

        # 每个位置的注意力熵（只对 j<=i 的有效位置归一化）
        entropies = []
        for h in range(num_heads):
            for i in range(n):
                p = attn[h, i, : i + 1]
                p = p[p > 0]
                entropies.append(-np.sum(p * np.log(p)) / np.log(i + 1) if i > 0 else 0.0)

        per_head_prev = [np.mean([attn[h, i, i - 1] for i in range(1, n)]) for h in range(num_heads)]
        stats.append({
            "layer": layer_idx + 1,
            "prev_token": float(prev_token),
            "self": float(self_attn),
            "first_token": float(first_token),
            "norm_entropy": float(np.mean(entropies)),
            "head_prev_token": [float(x) for x in per_head_prev],
        })
    return stats, outputs.attentions, tokenizer.convert_ids_to_tokens(ids[0])


def main():
    model, tokenizer = load_model()
    all_stats = []

    for text in PROMPTS:
        stats, _, _ = analyse_once(model, tokenizer, text)
        all_stats.append(stats)

    # 对 5 个提示词按层求平均
    layers = len(all_stats[0])
    summary = []
    for layer_idx in range(layers):
        values = [run[layer_idx] for run in all_stats]
        summary.append({
            "layer": layer_idx + 1,
            "prev_token": float(np.mean([v["prev_token"] for v in values])),
            "self": float(np.mean([v["self"] for v in values])),
            "first_token": float(np.mean([v["first_token"] for v in values])),
            "norm_entropy": float(np.mean([v["norm_entropy"] for v in values])),
        })

    print("layer  prev_token     self  first_token  norm_entropy")
    for s in summary:
        print(f"{s['layer']:>5}  {s['prev_token']:.4f}  {s['self']:.4f}  "
              f"{s['first_token']:.4f}  {s['norm_entropy']:.4f}")

    # 绘制：左图三类注意力随层变化，右图层×头的前一 token 注意力热图
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = [s["layer"] for s in summary]
    axes[0].plot(xs, [s["prev_token"] for s in summary], "o-", label="to previous token")
    axes[0].plot(xs, [s["self"] for s in summary], "s--", label="to itself")
    axes[0].plot(xs, [s["first_token"] for s in summary], "^:", label="to first token")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Mean attention weight")
    axes[0].set_title("GPT-2 attention patterns by layer")
    axes[0].set_xticks(xs)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # 每个 run 是一组 12 层，每层含 12 个头；堆叠后对 5 个提示词求平均
    head_matrix = np.array(
        [[layer["head_prev_token"] for layer in run] for run in all_stats]
    )  # [num_prompts, layer, head]
    head_matrix_mean = head_matrix.mean(axis=0)
    im = axes[1].imshow(head_matrix_mean, aspect="auto", cmap="viridis")
    axes[1].set_xlabel("Head")
    axes[1].set_ylabel("Layer")
    axes[1].set_title("Attention to previous token\n(mean over 5 prompts)")
    axes[1].set_xticks(range(model.config.n_head))
    axes[1].set_yticks(range(0, layers, 2))
    axes[1].set_yticklabels(range(1, layers + 1, 2))
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "attention_layer_stats.png", dpi=160)

    # 绘制 3 个代表层的平均注意力热图（3 个 prompt 拼接展示太挤，这里取第一个 prompt）
    text = PROMPTS[0]
    _, attentions, tokens = analyse_once(model, tokenizer, text)
    # 去掉 BPE 的 "Ġ" 前缀，用 "␣" 标出词前的空格，便于阅读
    labels = [t.replace("Ġ", "␣") for t in tokens]
    show_layers = [0, 5, 11]
    fig, axes = plt.subplots(1, len(show_layers), figsize=(15, 4.8))
    for ax, layer_idx in zip(axes, show_layers):
        matrix = attentions[layer_idx][0].float().mean(dim=0).cpu().numpy()
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1.0)
        ax.set_title(f"Layer {layer_idx + 1} (mean over 12 heads)")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Key token (attended to)")
        ax.set_ylabel("Query token")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("GPT-2 causal self-attention heatmaps (upper triangle is masked)")
    fig.tight_layout()
    fig.savefig(BASE_DIR / "attention_heatmaps.png", dpi=160)

    with open(BASE_DIR / "attention_stats.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": all_stats}, f, ensure_ascii=False, indent=2)
    print("Saved attention_stats.json, attention_layer_stats.png, attention_heatmaps.png")


if __name__ == "__main__":
    main()
