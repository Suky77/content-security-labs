"""P2 真实检测器实验包。

包含文本/图像特征工程、5 折评测、模型训练、推理封装与证据生成。
P0 的契约与流水线保持不变，P2 只是替换 detectors/ 下的实现。
"""

from __future__ import annotations

import os
from pathlib import Path

# 必须在 transformers 导入之前设置，保证 CLI 与训练脚本使用同一份模型缓存
_HF_HOME = Path(__file__).resolve().parents[2] / "models" / "hf_cache"
os.environ.setdefault("HF_HOME", str(_HF_HOME))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "0.2.0-p2"
