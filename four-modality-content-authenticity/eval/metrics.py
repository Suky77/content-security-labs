"""P3 统一评测指标：FPR/FNR、AUC、PR-AUC、bootstrap 置信区间与校准。

功能：
    - ``classification_metrics``：准确率、精确率、召回率、F1、FPR、FNR、
      ROC-AUC、PR-AUC（沿用 P2 的 1 = 伪造/AI 约定）；
    - ``bootstrap_interval``：对指标做 percentile bootstrap，返回 95% 区间；
    - ``reliability_png``：可靠性图（confidence vs accuracy）；
    - ``load_prediction_csv``：读取各评测脚本导出的逐样本预测 CSV。

原理：
    样本只有 50–100 条，单点指标波动很大；报告必须给出区间，
    否则“F1=0.96”会被误读为稳定结论。
    bootstrap 通过有放回重采样近似指标抽样分布，适合小样本、非正态场景。
    FPR（真实被判伪造）与 FNR（伪造被判真实）始终分开报告，
    对应内容安全中“误伤真实内容”与“放行伪造内容”两种不同代价。

作用：
    为 P3 全模态评测、融合对比与 P4 对抗实验提供同一套指标口径；
    避免“每个脚本一个算法”导致报告数字不可比。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from core.calibration import expected_calibration_error

__all__ = [
    "bootstrap_interval",
    "classification_metrics",
    "expected_calibration_error",
    "format_ci",
    "load_prediction_csv",
    "operating_points",
    "reliability_png",
]


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """二分类指标；1 = 伪造/AI。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "ece": float(expected_calibration_error(y_prob, y_true)),
    }
    if len(np.unique(y_true)) == 2:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["auc"] = None
        metrics["pr_auc"] = None
    return metrics


def _metric_values(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """重采样内部使用的轻量指标计算。"""
    y_pred = (y_prob >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    values = {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # ECE 也参与 bootstrap：小样本下“ECE 降了”常只是噪声，
        # 报告必须给出区间，而不是只报单点。
        "ece": float(expected_calibration_error(y_prob, y_true)),
    }
    if len(np.unique(y_true)) == 2:
        values["auc"] = float(roc_auc_score(y_true, y_prob))
    return values


def bootstrap_interval(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
    confidence: float = 0.95,
) -> dict[str, dict[str, float]]:
    """percentile bootstrap 95% 区间。

    Returns:
        {metric: {"point", "low", "high", "mean"}}
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.size == 0:
        return {}

    point = _metric_values(y_true, y_prob)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {key: [] for key in point}
    n = y_true.size
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        values = _metric_values(y_true[indices], y_prob[indices])
        for key in samples:
            if key in values:
                samples[key].append(values[key])

    alpha = (1.0 - confidence) / 2.0
    output: dict[str, dict[str, float]] = {}
    for key, values in samples.items():
        if not values:
            continue
        output[key] = {
            "point": float(point[key]),
            "low": float(np.quantile(values, alpha)),
            "high": float(np.quantile(values, 1 - alpha)),
            "mean": float(np.mean(values)),
        }
    return output


def operating_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fpr_budget: float = 0.05,
) -> dict[str, dict[str, float]]:
    """给出两个业务工作点：低误报与 F1 最优。

    - 低误报点：在 ``FPR ≤ fpr_budget`` 的约束下，选召回率最高的阈值，
      对应“宁漏勿错”的平台审核场景；
    - F1 最优点：平衡误报与漏报的阈值，对应通用检测场景。

    两个点的差异正是报告需要讨论的业务取舍，而不是只报一个 0.5。
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    thresholds = np.unique(np.round(np.concatenate([y_prob, [0.5]]), 6))
    records = [
        classification_metrics(y_true, y_prob, threshold=float(value))
        for value in thresholds
    ]

    best_f1 = max(
        records,
        key=lambda row: (row["f1"], row["accuracy"]),
    )
    under_budget = [
        row for row in records if row["fpr"] <= fpr_budget
    ]
    low_fpr = (
        max(under_budget, key=lambda row: (row["recall"], row["f1"]))
        if under_budget
        else min(records, key=lambda row: (row["fpr"], -row["recall"]))
    )
    return {
        "fpr_budget": float(fpr_budget),
        "low_fpr": low_fpr,
        "f1_optimal": best_f1,
    }


def format_ci(interval: dict[str, float]) -> str:
    """把 bootstrap 区间格式化为 ``0.94 [0.88, 0.98]``。"""
    return (
        f"{interval['point']:.3f} "
        f"[{interval['low']:.3f}, {interval['high']:.3f}]"
    )


def load_prediction_csv(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """读取评测脚本导出的预测 CSV，按方法分组。

    CSV 约定列：sid, label, fold, method, pred, prob（utf-8-sig）。
    同一方法的行保持原文件顺序，因此不同方法之间可按位置对齐。
    """
    groups: dict[str, dict[str, list]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            method = row["method"]
            group = groups.setdefault(method, {
                "sid": [], "label": [], "fold": [], "pred": [], "prob": [],
            })
            group["sid"].append(row["sid"])
            group["label"].append(1 if row["label"] == "fake" else 0)
            group["fold"].append(int(row["fold"]))
            group["pred"].append(int(row["pred"]))
            group["prob"].append(float(row["prob"]))
    return {
        method: {
            key: np.array(values)
            for key, values in group.items()
        }
        for method, group in groups.items()
    }


def reliability_png(
    probabilities: Iterable[float],
    labels: Iterable[int],
    path: Path,
    title: str,
    bins: int = 10,
) -> str | None:
    """绘制可靠性图：横轴平均置信度，纵轴实际准确率。

    对角线表示完美校准；点在对角线上方偏保守，下方偏过度自信。
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return None

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    p = np.asarray(list(probabilities), dtype=np.float64)
    y = np.asarray(list(labels), dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    confidences, accuracies, counts = [], [], []
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        mask = (p >= low) & (p <= high) if index == bins - 1 else (p >= low) & (p < high)
        if not mask.any():
            continue
        confidences.append(float(p[mask].mean()))
        accuracies.append(float(y[mask].mean()))
        counts.append(int(mask.sum()))

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=0.9,
            label="完美校准")
    max_count = max(counts) if counts else 1
    sizes = [24.0 + 70.0 * (count / max_count) ** 0.5 for count in counts]
    ax.plot(confidences, accuracies, color="#1F4E79", linewidth=1.2,
            marker="o", markersize=5, label="实际")
    ax.scatter(confidences, accuracies, s=sizes, color="#1F4E79", alpha=0.55,
               edgecolors="white", zorder=3)
    # 标注每个分箱的样本数：小样本下稀疏分箱的点不能过度解读
    for confidence, accuracy, count in zip(confidences, accuracies, counts):
        ax.annotate(
            f"n={count}", (confidence, accuracy),
            textcoords="offset points", xytext=(5, -10),
            fontsize=7, color="#555555",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("平均置信度", fontsize=9)
    ax.set_ylabel("实际准确率", fontsize=9)
    ax.set_title(title, fontsize=10, color="#1F4E79")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.as_posix()
