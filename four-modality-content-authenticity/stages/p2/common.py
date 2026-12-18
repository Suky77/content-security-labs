"""P2 公共工具：路径、manifest、指标与设备。

功能：
    - 统一 P2 的模型/特征/结果目录；
    - 从 P1 manifest 读取纳入样本与 5 折分配；
    - 计算二分类指标（含 FPR/FNR）与折间均值±标准差；
    - 设置 HF_HOME 到项目内目录，避免把大模型缓存写到系统盘。

原理：
    P2 的所有实验都以 P1 manifest 为唯一数据源，按 fold 列切分；
    指标函数显式分开 FPR（真实被判伪造）与 FNR（伪造被判真实），
    对应内容安全场景中两种不同代价的错误。

作用：
    避免训练脚本、评测脚本、检测器各自实现一套路径和指标，保证报告数字一致。
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]

# 在导入 transformers 之前设置缓存目录；setdefault 不覆盖用户已有设置
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# P2/P3 的权重已缓存到项目内；默认离线，避免官方 HEAD 超时阻塞实验。
# 需要下载新模型时：MMDET_ALLOW_HF_NETWORK=1 + HF_ENDPOINT=https://hf-mirror.com
if os.environ.get("MMDET_ALLOW_HF_NETWORK") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DATA_DIR = ROOT / "data"
MANIFEST = DATA_DIR / "manifest.csv"
FOLDS_FILE = DATA_DIR / "splits" / "folds_5.json"
MODEL_DIR = ROOT / "models" / "p2"
FEATURE_DIR = MODEL_DIR / "features"
ARTIFACT_DIR = ROOT / "artifacts" / "p2"
FIG_DIR = ROOT / "docs" / "figures_p2"
SEED = 2026


def ensure_dirs() -> None:
    """创建 P2 输出目录。"""
    for directory in (MODEL_DIR, FEATURE_DIR, ARTIFACT_DIR, FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_manifest_rows(modality: str | None = None) -> list[dict[str, Any]]:
    """读取 P1 manifest 中 included=True 的行。"""
    with MANIFEST.open(encoding="utf-8-sig") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row.get("included") == "True"
        ]
    if modality is not None:
        rows = [row for row in rows if row["modality"] == modality]
    return rows


def load_fold_assignments() -> dict[str, int]:
    """读取 P1 的 5 折 sid→fold 分配。"""
    payload = json.loads(FOLDS_FILE.read_text(encoding="utf-8"))
    return {str(sid): int(fold) for sid, fold in payload["assignments"].items()}


def labels(rows: list[dict[str, Any]]) -> np.ndarray:
    """把 real/fake 标签转成 0/1，1 表示伪造/AI。"""
    return np.array([1 if row["label"] == "fake" else 0 for row in rows], dtype=np.int64)


def fold_array(rows: list[dict[str, Any]], assignments: dict[str, int]) -> np.ndarray:
    """按 rows 顺序取折号。"""
    return np.array([assignments[row["sid"]] for row in rows], dtype=np.int64)


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """计算二分类指标。

    约定：1 = fake/AI，0 = real。
        FPR = 真实被判伪造的比例（误报）；
        FNR = 伪造被判真实的比例（漏报）。
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if y_prob is not None:
        distinct = np.unique(y_true)
        metrics["auc"] = (
            float(roc_auc_score(y_true, y_prob))
            if len(distinct) == 2 else None
        )
    return metrics


def fold_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    """计算每折指标及均值/标准差。"""
    per_fold = []
    for fold in sorted(set(int(value) for value in folds)):
        mask = folds == fold
        per_fold.append({
            "fold": fold,
            **binary_metrics(y_true[mask], y_pred[mask], y_prob[mask]),
        })
    keys = ["accuracy", "precision", "recall", "f1", "fpr", "fnr", "auc"]
    mean = {}
    std = {}
    for key in keys:
        values = [row[key] for row in per_fold if row.get(key) is not None]
        mean[key] = float(np.mean(values)) if values else None
        std[key] = float(np.std(values)) if values else None
    return {
        "overall": binary_metrics(y_true, y_pred, y_prob),
        "per_fold": per_fold,
        "mean": mean,
        "std": std,
    }


def save_json(path: Path, payload: Any) -> None:
    """统一 UTF-8 JSON 输出。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def get_device():
    """返回 torch 设备：有 CUDA 用 GPU，否则 CPU。"""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
