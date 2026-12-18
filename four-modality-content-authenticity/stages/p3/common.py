"""P3 公共路径与数据工具。

功能：
    - 定义 P3 的模型/特征/结果/插图目录；
    - 复用 P2 已验证的 manifest 读取、5 折分配与指标函数。

原理：
    P1 的 ``manifest.csv`` 与 ``splits/folds_5.json`` 是唯一数据底账，
    P3 不允许另建一套切分；指标函数继续沿用 P2 的约定
    （1 = fake/AI，FPR = 真实被判伪造，FNR = 伪造被判真实），
    这样 P2 与 P3 的数字可以直接横向比较。

作用：
    避免各脚本重复实现路径和指标，保证复现时数字一致。
"""

from __future__ import annotations

import os
from pathlib import Path

# 与 P2 一样，把 HF 缓存放在项目内，避免下载到系统盘用户目录
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# 模型已缓存；默认离线，避免官方 HEAD 请求超时阻塞特征提取与演示。
if os.environ.get("MMDET_ALLOW_HF_NETWORK") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models" / "p3"
FEATURE_DIR = MODEL_DIR / "features"
ARTIFACT_DIR = ROOT / "artifacts" / "p3"
FIG_DIR = ROOT / "docs" / "figures_p3"

SEED = 2026

# 复用 P2 的读取与指标实现，保持与 P2 完全相同的口径
from stages.p2.common import (  # noqa: E402  (路径常量之后导入)
    fold_array,
    fold_summary,
    get_device,
    labels,
    load_fold_assignments,
    load_manifest_rows,
    save_json,
)

__all__ = [
    "ARTIFACT_DIR",
    "DATA_DIR",
    "FEATURE_DIR",
    "FIG_DIR",
    "MODEL_DIR",
    "ROOT",
    "SEED",
    "fold_array",
    "fold_summary",
    "get_device",
    "labels",
    "load_fold_assignments",
    "load_manifest_rows",
    "save_json",
]


def ensure_dirs() -> None:
    """创建 P3 输出目录。"""
    for directory in (MODEL_DIR, FEATURE_DIR, ARTIFACT_DIR, FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
