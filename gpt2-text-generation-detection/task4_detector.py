"""运行 GPT-2 Output Detector，检测样例文本并研究文本长度的影响。

检测逻辑与 detector/server.py 完全一致：
  tokens = tokenizer.encode(text)[: max_length - 2]
  输入 = [bos] + tokens + [eos]，输出两分类 softmax（第 0 类 fake，第 1 类 real）。
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import logging
from pathlib import Path

import torch
from transformers import RobertaForSequenceClassification, RobertaTokenizer

logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR / "gpt-2-output-dataset"
CHECKPOINT = REPO_DIR / "detector-base.pt"
MODEL_DIR = REPO_DIR / "roberta-base"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LENGTHS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def load_model():
    print(f"Loading detector on {DEVICE} ...")
    data = torch.load(CHECKPOINT, map_location="cpu")
    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True
    )
    model.load_state_dict(data["model_state_dict"], strict=False)
    model.eval().to(DEVICE)

    tokenizer = RobertaTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    return model, tokenizer


def classify_tokens(model, tokenizer, tokens):
    """对给定的 token 序列（不含特殊 token）做分类，返回 fake/real 概率。"""
    tokens = tokens[: tokenizer.model_max_length - 2]
    ids = torch.tensor(
        [tokenizer.bos_token_id] + tokens + [tokenizer.eos_token_id]
    ).unsqueeze(0)
    mask = torch.ones_like(ids)

    with torch.no_grad():
        logits = model(ids.to(DEVICE), attention_mask=mask.to(DEVICE))[0]
        probs = logits.softmax(dim=-1)

    fake, real = probs.detach().cpu().flatten().tolist()
    return fake, real, len(tokens)


def detect(model, tokenizer, text):
    tokens = tokenizer.encode(text)
    all_tokens = len(tokens)
    fake, real, used_tokens = classify_tokens(model, tokenizer, tokens)
    return {
        "all_tokens": all_tokens,
        "used_tokens": used_tokens,
        "fake_probability": fake,
        "real_probability": real,
    }


def load_samples():
    fake_samples = []

    fake_samples.append(("task1_greedy", read_text(BASE_DIR / "task1_result.txt")))
    for name in ["baseline", "temperature_low", "temperature_high", "top_k_3", "top_p_075"]:
        text = read_text(BASE_DIR / f"task2_{name}.txt")
        # 去掉 task2 文件开头的实验参数说明
        if text.startswith("实验组："):
            text = text.split("\n\n", 1)[1].strip()
        fake_samples.append((f"task2_{name}", text))

    # 5 个不同提示词生成的长文本（用于长度实验）
    for path in sorted(BASE_DIR.glob("task4_fake_long_*.txt")):
        fake_samples.append((path.stem, read_text(path)))

    # 仓库中的说明文档均为人类撰写
    real_samples = [
        ("real_detection.md", read_text(REPO_DIR / "detection.md")),
        ("real_README.md", read_text(REPO_DIR / "README.md")),
        ("real_detector_README.md", read_text(REPO_DIR / "detector" / "README.md")),
    ]
    return fake_samples, real_samples


def run_sample_detection(model, tokenizer, fake_samples, real_samples):
    records = []
    for label, samples in (("fake", fake_samples), ("real", real_samples)):
        for name, text in samples:
            result = detect(model, tokenizer, text)
            result.update(name=name, label=label, truncated=result["used_tokens"] < result["all_tokens"])
            records.append(result)
    return records


def run_length_experiment(model, tokenizer, fake_samples, real_samples):
    groups = {}
    per_sample = {}

    for label, samples in (("fake", fake_samples), ("real", real_samples)):
        groups[label] = {}
        for name, text in samples:
            encoded = tokenizer.encode(text)
            per_sample[name] = {"label": label, "all_tokens": len(encoded), "curve": {}}
            for length in LENGTHS:
                if len(encoded) < length:
                    continue
                fake, real, used = classify_tokens(model, tokenizer, encoded[:length])
                per_sample[name]["curve"][length] = {
                    "fake_probability": fake,
                    "real_probability": real,
                    "used_tokens": used,
                }

    for label in ("fake", "real"):
        for length in LENGTHS:
            values = [
                s["curve"][length]["fake_probability"]
                for s in per_sample.values()
                if s["label"] == label and length in s["curve"]
            ]
            if values:
                groups[label][length] = {
                    "n": len(values),
                    "mean_fake_probability": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                }

    return {"groups": groups, "per_sample": per_sample}


def print_tables(records, length_results, out):
    def emit(line=""):
        print(line)
        out.write(line + "\n")

    emit("=== 1. 样例文本检测结果（与 Web UI 的 HTTP 接口一致） ===")
    emit(f"{'样本':<28}{'真实类别':<8}{'总token':>8}{'使用token':>10}{'fake概率':>10}{'real概率':>10}  判定")
    for r in records:
        verdict = "FAKE" if r["fake_probability"] >= 0.5 else "REAL"
        emit(
            f"{r['name']:<28}{r['label']:<10}{r['all_tokens']:>8}{r['used_tokens']:>10}"
            f"{r['fake_probability']*100:>9.2f}%{r['real_probability']*100:>9.2f}%  {verdict}"
        )

    emit()
    emit("=== 2. 文本长度实验（按 token 数截取前缀） ===")
    emit(f"{'长度':>6}{'fake样本数':>10}{'fake样本判为fake均值':>22}{'real样本数':>10}{'real样本判为fake均值':>22}{'准确率':>8}")
    for length in LENGTHS:
        fake_stat = length_results["groups"]["fake"].get(length)
        real_stat = length_results["groups"]["real"].get(length)
        if not fake_stat or not real_stat:
            continue
        correct = 0
        total = 0
        for sample in length_results["per_sample"].values():
            if length not in sample["curve"]:
                continue
            probability = sample["curve"][length]["fake_probability"]
            predicted_fake = probability >= 0.5
            correct += predicted_fake == (sample["label"] == "fake")
            total += 1
        accuracy = correct / total
        emit(
            f"{length:>6}{fake_stat['n']:>10}{fake_stat['mean_fake_probability']*100:>21.2f}%"
            f"{real_stat['n']:>10}{real_stat['mean_fake_probability']*100:>21.2f}%{accuracy*100:>7.1f}%"
        )


def plot_length_curve(length_results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for label, style in (("fake", "o-"), ("real", "s--")):
        points = length_results["groups"][label]
        xs = [l for l in LENGTHS if l in points]
        ys = [points[l]["mean_fake_probability"] for l in xs]
        ax.plot(xs, ys, style, label=f"{label} text (mean)")

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(LENGTHS)
    ax.set_xticklabels([str(l) for l in LENGTHS])
    ax.set_xlabel("Input length (tokens)")
    ax.set_ylabel("Predicted fake probability")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("GPT-2 Output Detector: effect of text length")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    print(f"Plot saved to {path}")


def main():
    model, tokenizer = load_model()
    fake_samples, real_samples = load_samples()

    print("\n检测样例文本 ...")
    records = run_sample_detection(model, tokenizer, fake_samples, real_samples)

    print("运行文本长度实验 ...")
    # task1/task2 样本共享同一提示词，低长度段前缀相同，会污染平均值；
    # 长度实验只使用 5 个不同提示词生成的长文本作为 fake 组。
    length_fake_samples = [(n, t) for n, t in fake_samples if n.startswith("task4_fake_long")]
    length_results = run_length_experiment(model, tokenizer, length_fake_samples, real_samples)

    with open(BASE_DIR / "task4_detection_results.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with open(BASE_DIR / "task4_length_results.json", "w", encoding="utf-8") as f:
        json.dump(length_results, f, ensure_ascii=False, indent=2)

    with open(BASE_DIR / "task4_results.txt", "w", encoding="utf-8") as f:
        print_tables(records, length_results, f)

    plot_length_curve(length_results, BASE_DIR / "task4_length_curve.png")


if __name__ == "__main__":
    main()
