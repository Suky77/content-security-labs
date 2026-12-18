"""P0 Dummy 检测器的公共工具。

功能：
    根据"模态 + 文件字节"的 sha256 生成稳定、可复现的占位分数与子信号，
    并组装成统一的 ``SignalSet``。

原理：
    P0 的目标是验证"契约 → 检测 → 融合 → 校准 → 决策 → 四层输出"的链路，
    不是验证检测能力。用哈希生成分数有两个好处：
        1. 同一文件多次运行结果完全一致，便于测试与截图；
        2. 不需要下载数据集或模型权重，任何机器都能跑通。
    分数被刻意分成"真实倾向 / 伪造倾向 / 边界样例"三个区间，
    方便演示四种判定中的三种（篡改尚无真实检测器，由单元测试覆盖）。

作用：
    - 为四个模态提供统一风格的占位输出；
    - 在证据与线索中反复声明"无检测意义"，避免被误当成真实实验结论；
    - P2/P3 替换真实检测器时，本文件可整体删除或保留用于回归测试。
"""

from __future__ import annotations

import hashlib
from typing import Any

from core.fusion import clamp01, fuse_probabilities
from core.schema import Modality, Sample, SignalSet

DISCLAIMER = "P0 Dummy 检测器：分数由文件哈希生成，仅用于验证系统链路，不代表真实鉴别能力。"


def compute_dummy_scores(raw: bytes, modality: Modality) -> dict[str, Any]:
    """根据内容哈希生成一组稳定的占位分数。

    返回字段：
        p_ai, p_tamper, signals, band_name

    分数设计（仅用于让演示覆盖不同判定）：
        - 40% 概率落入 0.10–0.35（真实倾向）；
        - 40% 概率落入 0.65–0.90（伪造倾向）；
        - 20% 概率落入 0.43–0.57（边界样例，常用于演示"存疑"）。
        p_tamper 保持在 0.02–0.20 的低区间：P0 尚未实现篡改检测，
        不应凭空产生"篡改"结论。
    """
    digest = hashlib.sha256(modality.value.encode("ascii") + b"|" + raw).hexdigest()
    # 取 6 个字节归一化到 [0,1]，作为可复现的"伪随机"数
    unit = [int(digest[i * 2:i * 2 + 2], 16) / 255.0 for i in range(6)]

    band = int(digest[4:6], 16) % 10
    if band < 4:
        base, band_name = 0.10 + 0.25 * unit[0], "真实倾向"
    elif band < 8:
        base, band_name = 0.65 + 0.25 * unit[0], "伪造倾向"
    else:
        base, band_name = 0.43 + 0.14 * unit[0], "边界样例"

    # 两个子信号在基准分附近小幅抖动，模拟"神经网络分数"与"取证分数"
    neural = clamp01(base + 0.04 * (unit[1] - 0.5))
    forensic = clamp01(base + 0.04 * (unit[2] - 0.5))
    signals = {
        "neural_score": round(neural, 4),
        "forensic_score": round(forensic, 4),
    }
    weights = {"neural_score": 0.6, "forensic_score": 0.4}
    p_ai = round(fuse_probabilities(signals, weights), 4)
    p_tamper = round(0.02 + 0.18 * unit[3], 4)

    return {
        "p_ai": p_ai,
        "p_tamper": p_tamper,
        "signals": signals,
        "band_name": band_name,
    }


def build_signal_set(
    sample: Sample,
    detector: str,
    version: str,
    observations: list[str],
) -> SignalSet:
    """把占位分数与模态观察值组装为 ``SignalSet``。"""
    scores = compute_dummy_scores(sample.raw, sample.modality)
    clues = [
        DISCLAIMER,
        f"占位分数带：{scores['band_name']}",
        *observations,
    ]
    return SignalSet(
        detector=detector,
        detector_version=version,
        p_ai=scores["p_ai"],
        p_tamper=scores["p_tamper"],
        signals=scores["signals"],
        evidence={
            "p0_band": scores["band_name"],
            "observations": list(observations),
            "p0_disclaimer": DISCLAIMER,
        },
        text_clues=clues,
        quality_warnings=list(sample.quality.warnings),
        notes=["P0 占位检测器：不可用于真实内容鉴别"],
    )
