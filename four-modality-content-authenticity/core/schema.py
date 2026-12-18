"""统一数据契约（Data Contract）模块。

功能：
    定义系统全部核心数据对象：
        - ``Sample``    ：输入侧，承载一个文件及其元信息；
        - ``SignalSet`` ：检测侧，承载某一检测器的分数、子信号与证据；
        - ``Report``    ：输出侧，固化"四层结果"。

原理：
    上层（融合、决策、CLI、评测）只依赖本模块的字段，不依赖具体模型。
    这就是依赖倒置：P2/P3 替换检测器时，只要仍返回 ``SignalSet``，
    融合、决策、输出格式和评测代码都无需改动。

作用：
    1. 用枚举固定"模态/判定/风险/处置"的合法取值；
    2. 用 ``__post_init__`` 做取值范围校验，尽早暴露脏数据；
    3. 用 ``to_dict`` / ``to_json`` 保证输出字段稳定、可被脚本消费。

四层结果的字段对应关系：
    ① 真伪判定 → ``Report.verdict``
    ② 置信度   → ``Report.confidence``
    ③ 证据     → ``Report.evidence``
    ④ 综合评估 → ``Report.authenticity`` + ``Report.risk_level``
                  + ``Report.recommended_action``
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 枚举：把"合法取值"写进类型系统，避免拼写错误和魔法字符串
# ---------------------------------------------------------------------------
class Modality(str, Enum):
    """系统支持的四种输入模态。"""

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"

    @property
    def zh(self) -> str:
        """返回中文名称，供 CLI、图表和报告使用。"""
        return {
            "text": "文字",
            "image": "图片",
            "audio": "音频",
            "video": "视频",
        }[self.value]


class Verdict(str, Enum):
    """真伪判定（四分类）。

    前三种是自动裁决结果；"存疑"不是第四种"内容类型"，
    而是系统主动弃权、建议人工复核的状态（详见 core/decision.py）。
    """

    REAL = "真实"
    AI_GENERATED = "AI生成"
    TAMPERED = "篡改"
    SUSPICIOUS = "存疑"


class RiskLevel(str, Enum):
    """真实性综合评估的风险等级。"""

    LOW = "低"
    MEDIUM = "中"
    HIGH = "高"


class RecommendedAction(str, Enum):
    """给业务侧的处置建议。

    注意：这是示例策略，不是内容平台的真实审核规则；
    阈值与动作应在真实业务中按误报/漏报代价重新配置。
    """

    PASS = "通过"
    MANUAL_REVIEW = "人工复核"
    BLOCK = "拦截"


# ---------------------------------------------------------------------------
# 校验工具
# ---------------------------------------------------------------------------
def _check_probability(value: float, name: str) -> None:
    """确保概率/分数位于 [0, 1]，越界说明检测器或融合逻辑有 bug。"""
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是数值，实际为 {type(value).__name__}")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} 必须位于 [0, 1]，实际为 {value}")


# ---------------------------------------------------------------------------
# 输入侧对象
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class Quality:
    """输入质量探针结果。

    作用：低分辨率、短音频、过短文本等问题不一定让程序报错，
    但会显著影响检测可信度，因此单独记录为 ``warnings``，
    让报告能说明"这个结论是在什么质量条件下得到的"。
    """

    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    char_count: int | None = None
    warnings: list[str] = field(default_factory=list)

    def add_warning(self, message: str) -> None:
        """去重添加告警，避免同一问题被多个模块重复写入。"""
        if message not in self.warnings:
            self.warnings.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "duration_s": self.duration_s,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "char_count": self.char_count,
            "warnings": list(self.warnings),
        }


@dataclass(slots=True)
class Sample:
    """一个待检测文件在系统内部的统一表示。

    原理：把"路径、字节、哈希、模态、质量"一次性准备好，
    后续检测器只面对结构稳定的对象，不再各自处理扩展名和编码问题。
    """

    sid: str                         # 样本 ID：模态前缀 + 内容哈希前 12 位
    modality: Modality              # 自动识别或用户指定的模态
    path: Path                      # 原始文件路径
    raw: bytes                      # 文件原始字节（P0 全量读入）
    sha256: str                     # 完整内容哈希，用于去重与复现
    size_bytes: int                 # 文件大小
    quality: Quality = field(default_factory=Quality)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转成 JSON 友好的字典；刻意不包含 raw，避免输出巨大 base64。"""
        return {
            "sid": self.sid,
            "modality": self.modality.value,
            "path": str(self.path),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "quality": self.quality.to_dict(),
            "meta": dict(self.meta),
        }


# ---------------------------------------------------------------------------
# 检测侧对象
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class SignalSet:
    """一个检测器对单个样本的输出。

    字段说明：
        p_ai             检测器给出的 P(AI 生成)，未校准；
        p_tamper         可选的 P(篡改)，未实现时为 None；
        signals          可解释的子信号分数，仅用于证据展示；
        evidence         结构化证据（观察值、占位说明等）；
        text_clues       给报告直接引用的中文线索；
        quality_warnings 检测器视角发现的额外质量问题。
    """

    detector: str
    detector_version: str
    p_ai: float
    p_tamper: float | None = None
    signals: dict[str, float] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    text_clues: list[str] = field(default_factory=list)
    quality_warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # P5 质量门控：短文本等低质量输入统一在决策层处理。
    quality_flags: dict[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_probability(self.p_ai, "p_ai")
        if self.p_tamper is not None:
            _check_probability(self.p_tamper, "p_tamper")
        for name, value in self.signals.items():
            _check_probability(value, f"signals[{name}]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "detector_version": self.detector_version,
            "p_ai": self.p_ai,
            "p_tamper": self.p_tamper,
            "signals": dict(self.signals),
            "evidence": dict(self.evidence),
            "text_clues": list(self.text_clues),
            "quality_warnings": list(self.quality_warnings),
            "notes": list(self.notes),
            "quality_flags": dict(self.quality_flags),
        }


# ---------------------------------------------------------------------------
# 输出侧对象
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class Report:
    """最终四层结果。

    与 PPT 输出规范的对应：
        ① 真伪判定：verdict
        ② 置信度：confidence（校准后概率）
        ③ 证据：evidence（信号、证据文件路径、文本线索）
        ④ 综合评估：authenticity + risk_level + recommended_action
    """

    sid: str
    input_path: str
    modality: Modality
    verdict: Verdict
    confidence: float
    authenticity: float
    risk_level: RiskLevel
    recommended_action: RecommendedAction
    abstain: bool
    abstain_reason: str
    explanation: str
    evidence: dict[str, Any]
    quality: Quality
    scores: dict[str, float]
    latency_ms: int
    analyzed_at: str
    detector: str

    def __post_init__(self) -> None:
        _check_probability(self.confidence, "confidence")
        _check_probability(self.authenticity, "authenticity")
        for name, value in self.scores.items():
            _check_probability(value, f"scores[{name}]")
        if self.latency_ms < 0:
            raise ValueError("latency_ms 不能为负")

    def to_dict(self) -> dict[str, Any]:
        """稳定、扁平的四层输出结构，便于保存、批处理与评测脚本读取。"""
        return {
            "sid": self.sid,
            "input_path": self.input_path,
            "modality": self.modality.value,
            "verdict": self.verdict.value,
            "confidence": self.confidence,
            "authenticity": self.authenticity,
            "risk_level": self.risk_level.value,
            "recommended_action": self.recommended_action.value,
            "abstain": self.abstain,
            "abstain_reason": self.abstain_reason,
            "explanation": self.explanation,
            "scores": dict(self.scores),
            "evidence": dict(self.evidence),
            "quality": self.quality.to_dict(),
            "latency_ms": self.latency_ms,
            "analyzed_at": self.analyzed_at,
            "detector": self.detector,
        }

    def to_json(self, indent: int = 2) -> str:
        """输出 UTF-8 中文 JSON；ensure_ascii=False 便于人工阅读。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
