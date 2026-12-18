"""全局配置模块。

功能：
    集中存放项目路径、输入限制、决策阈值与质量门控参数。

原理：
    Python 包被导入时，本模块用 ``__file__`` 反推项目根目录，
    因此不依赖运行时的当前工作目录，也不会把盘符或绝对路径写死。
    所有"可调参数"集中在这里，实验报告中的参数表可以直接引用。

作用：
    - 保证各模块使用同一套阈值，避免"代码里一个值、报告里另一个值"；
    - P0 只放流程相关参数，P2/P3 的模型超参数、融合权重再追加。
"""

from __future__ import annotations

import os
from pathlib import Path

# 项目根目录 = 本文件的上两级（core/config.py -> core -> 项目根）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# Hugging Face 模型缓存：优先复用项目内缓存，其次复用用户已有的标准缓存，
# 避免为同一个 GPT-2 权重重复占用 500+ MB 空间。显式设置的 HF_HOME 永远优先。
# 默认离线加载；需要下载新模型时设置 MMDET_ALLOW_HF_NETWORK=1。
def _default_hf_home() -> Path:
    local_cache = PROJECT_ROOT / "models" / "hf_cache"
    if (local_cache / "hub").exists():
        return local_cache
    user_cache = Path.home() / ".cache" / "huggingface"
    if (user_cache / "hub").exists():
        return user_cache
    return local_cache


os.environ.setdefault("HF_HOME", str(_default_hf_home()))
if os.environ.get("MMDET_ALLOW_HF_NETWORK") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# 输出与文档目录
# 允许用环境变量覆盖证据目录，主要用途：
#   1. 单元测试把产物写入临时目录，避免污染项目 artifacts/；
#   2. 部署时把证据写到独立数据盘。
_ARTIFACTS_ENV = os.environ.get("MMDET_ARTIFACTS_DIR")
ARTIFACTS_DIR: Path = (
    Path(_ARTIFACTS_ENV).expanduser().resolve()
    if _ARTIFACTS_ENV
    else PROJECT_ROOT / "artifacts"
)
DOCS_FIGURES_DIR: Path = PROJECT_ROOT / "docs" / "figures"
DEMO_DATA_DIR: Path = PROJECT_ROOT / "data" / "demo"

# 单文件大小上限：P0 会把整个文件读入内存，设置上限是"系统自身安全"的最小实现，
# 避免误传超大视频导致演示机卡死。P2/P3 改成流式读取后可放宽。
MAX_FILE_BYTES: int = 200 * 1024 * 1024  # 200 MiB

# ------------------------- 决策阈值 -------------------------
# 这些阈值对应报告中的"工作点"。P3 将用验证集按 FPR 预算（如 FPR <= 5%）
# 重新选择，而不是拍脑袋固定；P0 先用一组可解释的默认值打通流程。
ABSTAIN_MARGIN: float = 0.15      # top1 与 top2 的分数差小于该值 → 存疑
MIN_TOP_SCORE: float = 0.50       # 最高类别分数低于该值 → 存疑
RISK_HIGH_BELOW: float = 0.40     # 真实性评分 < 0.40 → 高风险
RISK_MEDIUM_BELOW: float = 0.70   # 0.40 <= 真实性 < 0.70 → 中风险

# --------------------- P5 主辅证据锚定决策 ---------------------
# 主证据（任务专用/非可微分支）强判时直接裁决；辅助证据（CLIP 等）
# 只能在主证据不确定时加强方向，或与主证据冲突时触发复核。
# 阈值固定而不在测试集上搜索，避免小样本调参过拟合。
ANCHOR_HIGH: float = 0.70         # 主/辅证据强判 AI 的下限
ANCHOR_LOW: float = 0.30          # 主/辅证据强判真实的上限
TAMPER_DECISION: float = 0.60     # Face X-Ray 等篡改证据的自动裁决阈值
# 只有 Face X-Ray 非常确信时才输出“篡改”类；否则仍按 AI/融合判定。
# 该阈值在 S2 5 折折外离线评估中确定：0.90 时 33/49 伪造视频判篡改，
# 45/49 真实视频保持真实，自动 F1 0.911→0.920，复核率 14.3%→10.2%。
FACE_XRAY_TAMPER_THRESHOLD: float = 0.90
SHORT_TEXT_CONFIDENCE_CAP: float = 0.70  # 50–150 token 文本的置信度上限

# ------------------------- 质量门控 -------------------------
# P0 只把这些问题写成 warning；P3 将用它们限制置信度上限或强制"存疑"，
# 防止低质量输入得到高把握的错误结论。
MIN_IMAGE_SIDE: int = 96          # 图像最短边低于 96 px 时告警
MIN_TEXT_CHARS: int = 30          # 文本少于 30 字符时告警
MIN_AUDIO_SECONDS: float = 1.0    # 音频短于 1 秒时告警
