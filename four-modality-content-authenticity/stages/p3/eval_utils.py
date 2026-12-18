"""P3 通用评测工具：5 折评测、选型、最终模型与图表导出。

功能：
    - ``evaluate_dense_methods``：对若干稠密特征组做同一套分层 5 折评测；
    - ``select_method``：在“非捷径基线”中按 F1、AUC 选主方法；
    - ``train_final_models``：在全部样本上训练各方法，返回可 joblib 保存的
      {scaler, clf} 结构；
    - ``save_predictions`` / ``confusion_png`` / ``serializable``：与 P2 相同
      的产物格式，便于报告直接对比。

原理：
    - 每个折内重新拟合标准化器与分类器，测试折不参与任何拟合，杜绝泄漏；
    - 分类器固定为逻辑回归，超参数固定，不做测试集调参；
    - 图像/音频/视频共用这一套工具，报告口径完全一致。

作用：
    音频与视频评测共享同一实现，避免各写一套指标导致报告数字不可比。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stages.p2.common import SEED, fold_summary


def classifier() -> LogisticRegression:
    """固定超参数的逻辑回归；balanced 处理类别不平衡。"""
    return LogisticRegression(
        C=1.0,
        max_iter=5000,
        class_weight="balanced",
        solver="liblinear",
        random_state=SEED,
    )


def _predict(clf, X) -> tuple[np.ndarray, np.ndarray]:
    prob = clf.predict_proba(X)[:, 1]
    return (prob >= 0.5).astype(np.int64), prob


def evaluate_dense_methods(
    features: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    tag: str = "audio",
) -> dict[str, dict[str, Any]]:
    """对每个特征组做同一套 5 折评测。

    Returns:
        {method: {"pred": 数组, "prob": 数组, "summary": 指标字典}}
    """
    results: dict[str, dict[str, Any]] = {}
    for method, X in features.items():
        pred = np.zeros_like(y)
        prob = np.zeros(len(y), dtype=np.float64)
        for fold in sorted(set(int(value) for value in folds)):
            train_idx = np.where(folds != fold)[0]
            test_idx = np.where(folds == fold)[0]
            scaler = StandardScaler().fit(X[train_idx])
            clf = classifier().fit(scaler.transform(X[train_idx]), y[train_idx])
            pred[test_idx], prob[test_idx] = _predict(
                clf, scaler.transform(X[test_idx])
            )
        results[method] = {
            "pred": pred,
            "prob": prob,
            "summary": fold_summary(y, pred, prob, folds),
        }
        overall = results[method]["summary"]["overall"]
        print(
            f"  {tag}/{method}: F1={overall['f1']:.3f}, "
            f"FPR={overall['fpr']:.3f}, FNR={overall['fnr']:.3f}, "
            f"AUC={overall.get('auc')}"
        )
    return results


def select_method(
    results: dict[str, dict[str, Any]],
    candidates: list[str],
) -> str:
    """在候选方法中按 (F1, AUC) 字典序选主方法。

    捷径基线（如 duration_only）不传入 ``candidates``，只用于量化偏差，
    这样避免“用元数据/时长”这种不反映内容真伪的信号被选为部署模型。
    """
    available = [name for name in candidates if name in results]
    if not available:
        raise ValueError(f"候选方法都不可用：{candidates}")
    return max(
        available,
        key=lambda name: (
            results[name]["summary"]["overall"]["f1"],
            results[name]["summary"]["overall"].get("auc") or 0.0,
        ),
    )


def train_final_models(
    features: dict[str, np.ndarray],
    y: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """在全部样本上训练每个方法的标准化器与分类器。"""
    models: dict[str, dict[str, Any]] = {}
    for method, X in features.items():
        scaler = StandardScaler().fit(X)
        clf = classifier().fit(scaler.transform(X), y)
        models[method] = {"scaler": scaler, "clf": clf}
    return models


def serializable(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """去掉数组，只保留指标，便于写 JSON。"""
    return {
        method: payload["summary"]
        for method, payload in results.items()
    }


def save_predictions(
    path: Path,
    rows: list[dict[str, Any]],
    folds: np.ndarray,
    results: dict[str, dict[str, Any]],
) -> None:
    """导出逐样本预测（utf-8-sig，Excel 直接可读）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sid", "label", "fold", "method", "pred", "prob"])
        for method, payload in results.items():
            for index, row in enumerate(rows):
                writer.writerow([
                    row["sid"],
                    row["label"],
                    int(folds[index]),
                    method,
                    int(payload["pred"][index]),
                    f"{float(payload['prob'][index]):.6f}",
                ])


def confusion_png(
    y_true: np.ndarray,
    payload: dict[str, Any],
    title: str,
    path: Path,
) -> None:
    """保存归一化混淆矩阵（行归一化，便于看每类的错误率）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        payload["pred"],
        display_labels=["真实", "伪造/AI"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
        normalize="true",
        values_format=".2f",
    )
    ax.set_title(title, fontsize=11, color="#1F4E79")
    ax.set_xlabel("预测标签", fontsize=9)
    ax.set_ylabel("真实标签", fontsize=9)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
