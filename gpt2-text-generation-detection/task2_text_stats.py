"""对任务二各参数组的生成文本做简单统计，并计算 GPT-2 下的平均负对数似然。

统计指标：
  - chars / tokens：字符数与 GPT-2 BPE token 数
  - TTR：type-token ratio，不同词形数 / 总词数（衡量词汇多样性）
  - distinct-2：不同 bigram 数 / 总 bigram 数
  - rep-3：重复 trigram 占比（1 - distinct-3）
  - mean_nll：用 GPT-2 计算续写部分的平均 token 负对数似然，
              数值越大表示文本越“出乎模型意料”（越不典型）

结果写入 task2_stats.json，并绘制 task2_parameter_comparison.png。
"""

import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
PROMPT = "The importance of protecting personal information in the digital age is"
GROUPS = ["baseline", "temperature_low", "temperature_high", "top_k_3", "top_p_075"]


def read_generated(name: str) -> str:
    """读取 task2 结果文件，去掉开头的参数说明。"""
    text = (BASE_DIR / f"task2_{name}.txt").read_text(encoding="utf-8")
    return text.split("\n\n", 1)[1].strip()


def word_stats(text: str) -> dict:
    words = re.findall(r"[A-Za-z']+", text.lower())
    bigrams = list(zip(words, words[1:]))
    trigrams = list(zip(words, words[1:], words[2:]))
    return {
        "chars": len(text),
        "words": len(words),
        "ttr": len(set(words)) / max(len(words), 1),
        "distinct_2": len(set(bigrams)) / max(len(bigrams), 1),
        "rep_3": 1 - len(set(trigrams)) / max(len(trigrams), 1),
    }


@torch.no_grad()
def mean_nll(model, tokenizer, generated: str) -> dict:
    """计算提示词之后续写部分的平均负对数似然。"""
    prompt_ids = tokenizer(PROMPT, return_tensors="pt")["input_ids"]
    full_ids = tokenizer(generated, return_tensors="pt")["input_ids"]
    if full_ids.shape[1] <= prompt_ids.shape[1]:
        return {"mean_nll": float("nan"), "ppl": float("nan")}

    out = model(full_ids, labels=full_ids)
    logits = out.logits[0, prompt_ids.shape[1] - 1 : -1]
    target = full_ids[0, prompt_ids.shape[1] :]
    nll = torch.nn.functional.cross_entropy(logits, target, reduction="mean")
    return {"mean_nll": nll.item(), "ppl": torch.exp(nll).item()}


def main():
    tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True)
    model.eval()

    results = {}
    for name in GROUPS:
        text = read_generated(name)
        stats = word_stats(text)
        stats["tokens"] = len(tokenizer.encode(text))
        stats.update(mean_nll(model, tokenizer, text))
        stats["text"] = text
        results[name] = stats
        print(f"{name:<18} tokens={stats['tokens']:>4} TTR={stats['ttr']:.3f} "
              f"distinct-2={stats['distinct_2']:.3f} rep-3={stats['rep_3']:.3f} "
              f"mean_nll={stats['mean_nll']:.3f} ppl={stats['ppl']:.2f}")

    (BASE_DIR / "task2_stats.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 两幅并排的小图：词汇多样性与平均负对数似然
    labels = ["baseline\n(T=1, k=50)", "T=0.5", "T=2.0", "k=3", "p=0.75"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

    axes[0].bar(labels, [results[n]["ttr"] for n in GROUPS], color=colors)
    axes[0].set_ylabel("Type-token ratio (TTR)")
    axes[0].set_title("Lexical diversity")
    axes[0].set_ylim(0, 1.0)

    axes[1].bar(labels, [results[n]["mean_nll"] for n in GROUPS], color=colors)
    axes[1].set_ylabel("Mean token NLL (GPT-2)")
    axes[1].set_title("Typicality under GPT-2")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "task2_parameter_comparison.png", dpi=160)
    print("Saved task2_stats.json and task2_parameter_comparison.png")


if __name__ == "__main__":
    main()
