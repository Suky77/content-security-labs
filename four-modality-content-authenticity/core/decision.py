"""决策与综合评估模块。

功能：
    把校准后的概率转换成四层结果中的：
        ① 真伪判定（真实 / AI生成 / 篡改 / 存疑）
        ② 置信度
        ④ 真实性评分、风险等级与处置建议
    并给出可写入报告的自然语言解释。

原理（三分数 + 弃权）：
    设 p = P(AI生成)，t = P(篡改)，两者相互独立地"争夺"真实性：
        s_real   = (1 - p) · (1 - t)
        s_ai     = p · (1 - t)
        s_tamper = t
    三者之和恰为 1，可直接比较。最高分不足 0.50，或第一、第二名的差距
    小于 0.15 时，说明证据不足以支持自动裁决，系统输出"存疑"并建议人工复核——
    在内容安全场景中，"明确说不知道"比"自信地判错"更安全。

作用：
    - 固定判定策略，避免每个检测器各写一套阈值；
    - 把"误报/漏报"的业务影响显式化：高风险且高置信的伪造才建议拦截，
      其余交给人工，降低误伤真实内容的概率。
    - 阈值集中在 core/config.py，P3 可按 FPR 预算重新标定。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from core.config import (
    ABSTAIN_MARGIN,
    MIN_TOP_SCORE,
    RISK_HIGH_BELOW,
    RISK_MEDIUM_BELOW,
    SHORT_TEXT_CONFIDENCE_CAP,
)
from core.schema import RecommendedAction, RiskLevel, Verdict


@dataclass(slots=True)
class Assessment:
    """一次判定的完整中间结果，供流水线组装 ``Report``。"""

    verdict: Verdict
    confidence: float
    authenticity: float
    risk_level: RiskLevel
    recommended_action: RecommendedAction
    abstain: bool
    abstain_reason: str
    scores: dict[Verdict, float]


def compute_scores(p_ai: float, p_tamper: float = 0.0) -> dict[Verdict, float]:
    """按"独立性假设"计算三类分数。

    Args:
        p_ai: 校准后的 P(AI 生成)。
        p_tamper: 校准后的 P(篡改)；未实现篡改检测时传 0。

    Returns:
        三个分数，和为 1。
    """
    p = float(p_ai)
    t = float(p_tamper)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p_ai 必须位于 [0, 1]，实际为 {p_ai}")
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"p_tamper 必须位于 [0, 1]，实际为 {p_tamper}")

    return {
        Verdict.REAL: (1.0 - p) * (1.0 - t),
        Verdict.AI_GENERATED: p * (1.0 - t),
        Verdict.TAMPERED: t,
    }


def _risk_from_authenticity(authenticity: float) -> RiskLevel:
    """真实性越低，风险越高；阈值来自全局配置，便于报告引用。"""
    if authenticity < RISK_HIGH_BELOW:
        return RiskLevel.HIGH
    if authenticity < RISK_MEDIUM_BELOW:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _recommend_action(
    verdict: Verdict,
    risk: RiskLevel,
    confidence: float,
    abstain: bool,
) -> RecommendedAction:
    """示例处置策略（不是通用审核规则）。

    设计意图：
        - 弃权 → 人工复核；
        - 低风险且判真实 → 通过；
        - 高风险、高置信地判为 AI生成/篡改 → 拦截；
        - 其余边界情况 → 人工复核。
    这样可以避免把"低置信但高风险"的内容直接拦截，降低误报伤害。
    """
    if abstain:
        return RecommendedAction.MANUAL_REVIEW
    if risk is RiskLevel.LOW and verdict is Verdict.REAL:
        return RecommendedAction.PASS
    if (
        risk is RiskLevel.HIGH
        and verdict in (Verdict.AI_GENERATED, Verdict.TAMPERED)
        and confidence >= 0.80
    ):
        return RecommendedAction.BLOCK
    return RecommendedAction.MANUAL_REVIEW


def assess(p_ai: float, p_tamper: float | None = None) -> Assessment:
    """执行四分类决策与综合评估。

    Args:
        p_ai: 校准后的 P(AI 生成)。
        p_tamper: 校准后的 P(篡改)；None 视为 0（P0 尚未实现篡改检测）。

    Returns:
        Assessment：包含判定、置信度、真实性、风险、处置、弃权原因与三类分数。
    """
    t = 0.0 if p_tamper is None else float(p_tamper)
    scores = compute_scores(p_ai, t)

    # 按分数从高到低排序；Python 的 sorted 是稳定排序，同分时保持定义顺序
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    (top_verdict, top_score), (_, second_score) = ranked[0], ranked[1]
    margin = top_score - second_score

    reasons: list[str] = []
    if top_score < MIN_TOP_SCORE:
        reasons.append(f"最高类别分数 {top_score:.2f} 低于 {MIN_TOP_SCORE:.2f}")
    if margin < ABSTAIN_MARGIN:
        reasons.append(
            f"第一、第二类别仅差 {margin:.2f}（阈值 {ABSTAIN_MARGIN:.2f}）"
        )

    abstain = bool(reasons)
    verdict = Verdict.SUSPICIOUS if abstain else top_verdict
    confidence = round(top_score, 4)
    authenticity = round(1.0 - max(float(p_ai), t), 4)
    risk = _risk_from_authenticity(authenticity)

    # 弃权意味着"证据不足"本身就是风险，至少提到中风险，避免被当成低风险放行
    if abstain and risk is RiskLevel.LOW:
        risk = RiskLevel.MEDIUM

    action = _recommend_action(verdict, risk, confidence, abstain)

    return Assessment(
        verdict=verdict,
        confidence=confidence,
        authenticity=authenticity,
        risk_level=risk,
        recommended_action=action,
        abstain=abstain,
        abstain_reason="；".join(reasons),
        scores={name: round(value, 4) for name, value in scores.items()},
    )


def render_explanation(assessment: Assessment, clues: list[str]) -> str:
    """生成可直接放入报告的中文解释。

    注意：解释只复述"模型看到了什么"，不宣称因果结论；
    证据是支持性信号，最终裁决仍需结合来源、上下文与人工复核。
    """
    parts = [
        f"判定为「{assessment.verdict.value}」",
        f"置信度 {assessment.confidence:.2f}",
        f"真实性评分 {assessment.authenticity:.2f}（{assessment.risk_level.value}风险）",
    ]
    if assessment.abstain:
        parts.append(f"系统放弃自动裁决：{assessment.abstain_reason}")
    if clues:
        # 去掉线索自带的句末标点，避免拼出"；。"双层标点
        clean_clues = [clue.rstrip("。；; ") for clue in clues[:3] if clue.strip()]
        if clean_clues:
            parts.append("主要线索：" + "；".join(clean_clues))
    parts.append(f"建议：{assessment.recommended_action.value}")
    return "；".join(parts) + "。"


def apply_quality_gate(
    assessment: Assessment,
    quality_flags: dict[str, bool] | None = None,
) -> Assessment:
    """把质量标志作用到判定结果上（不改变检测器模型）。

    这是 P5 从 ``core.policy`` 合并回来的唯一保留能力；决策层的
    主辅证据锚定规则（anchor）已被证明无优化效果并归档，不再进入最终代码。

    规则尽量保守：
        - ``text_non_latin_dominant``：当前文本模型只适配英文，强制存疑/复核；
        - ``text_very_short``：强制存疑/人工复核；
        - ``text_short``：置信度上限 0.70，AI/篡改自动“拦截”降为复核；
        - ``video_no_face``：只追加说明，不改变判定（已回退帧级融合）。
        - ``advisory_only``：只提供辅助线索，不自动通过或拦截。
    """
    flags = dict(quality_flags or {})
    reasons = [assessment.abstain_reason] if assessment.abstain_reason else []

    if flags.get("text_non_latin_dominant"):
        reasons.append(
            "文本以非拉丁字符为主；当前文本 MVP 仅按英文新闻训练，不适用于该语言域"
        )
        risk = assessment.risk_level
        if risk is RiskLevel.LOW:
            risk = RiskLevel.MEDIUM
        return replace(
            assessment,
            verdict=Verdict.SUSPICIOUS,
            risk_level=risk,
            recommended_action=RecommendedAction.MANUAL_REVIEW,
            abstain=True,
            abstain_reason="；".join(reasons),
        )

    if flags.get("text_very_short"):
        reasons.append("文本过短（<50 token），长度效应使检测结论不可靠")
        risk = assessment.risk_level
        if risk is RiskLevel.LOW:
            risk = RiskLevel.MEDIUM
        return replace(
            assessment,
            verdict=Verdict.SUSPICIOUS,
            confidence=min(assessment.confidence, SHORT_TEXT_CONFIDENCE_CAP),
            risk_level=risk,
            recommended_action=RecommendedAction.MANUAL_REVIEW,
            abstain=True,
            abstain_reason="；".join(reasons),
        )

    updated = assessment
    if flags.get("text_short"):
        reasons.append(
            f"文本较短（<150 token），置信度上限 {SHORT_TEXT_CONFIDENCE_CAP:.2f}"
        )
        confidence = min(assessment.confidence, SHORT_TEXT_CONFIDENCE_CAP)
        action = _recommend_action(
            assessment.verdict, assessment.risk_level, confidence,
            assessment.abstain,
        )
        updated = replace(
            assessment,
            confidence=confidence,
            recommended_action=action,
            abstain_reason="；".join(reasons),
        )

    if flags.get("video_no_face") and updated.verdict is not Verdict.TAMPERED:
        reasons = [updated.abstain_reason] if updated.abstain_reason else []
        reasons.append("视频未稳定检出人脸，人脸混合边界证据不可用")
        updated = replace(updated, abstain_reason="；".join(reasons))
    if (
        flags.get("advisory_only")
        and updated.recommended_action is not RecommendedAction.MANUAL_REVIEW
    ):
        reasons = [updated.abstain_reason] if updated.abstain_reason else []
        reasons.append("当前文本 MVP 仅提供辅助线索，不自动通过或拦截")
        updated = replace(
            updated,
            recommended_action=RecommendedAction.MANUAL_REVIEW,
            abstain_reason="；".join(reasons),
        )
    return updated
