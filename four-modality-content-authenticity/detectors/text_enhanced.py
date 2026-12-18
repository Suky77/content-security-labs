"""英文文本唯一主方案：原 TF-IDF + 风格统计 + GPT-2 组合模型。

默认入口 ``MMDET_DETECTOR_MODE=text`` 使用本类；纯 TF-IDF 仅作为
``text_baseline`` 对照。GPT-2 权重不随包，优先复用已有 Hugging Face 缓存。
复用原 ``TextDetector`` 的计算，并在外层加域外弃权与仅辅助复核策略。
"""

from __future__ import annotations

from core.input_adapter import decode_text
from core.schema import Sample, SignalSet
from detectors.text_detector import TextDetector as LegacyTextDetector
from detectors.text_tfidf import _non_latin_is_dominant


def apply_text_safety(raw: SignalSet, text: str) -> SignalSet:
    """在主方案结果上补充弃权、范围定位和辅助说明。

    不改变原模型分数，避免把策略问题和模型能力混在一起。
    """
    flags = dict(raw.quality_flags)
    flags["advisory_only"] = True
    if _non_latin_is_dominant(text):
        flags["text_non_latin_dominant"] = True
        warning = (
            "文本以非拉丁字符为主；历史英文增强模型不适用于该语言域，"
            "已强制转人工复核"
        )
        if warning not in raw.quality_warnings:
            raw.quality_warnings = [*raw.quality_warnings, warning]

    raw.quality_flags = flags
    raw.text_clues = [
        *raw.text_clues,
        "英文文本主方案（TF-IDF+风格+GPT-2）只在原英文数据域内评估；"
        "当前仅作复核线索，不自动通过或拦截",
    ]
    raw.notes = [
        *raw.notes,
        "唯一对外主方案：复用已有 GPT-2 缓存，权重不随包分发",
    ]
    raw.evidence = {
        **raw.evidence,
        "model_role": "primary_english_text",
        "training_domain": "英文新闻/说明类文本（OpenTuringBench + HuffPost）",
        "scope_note": "仅在原公开英文基准域内评估，未证明跨域泛化",
    }
    return raw


class TextEnhancedDetector(LegacyTextDetector):
    """原英文组合模型的咨询式封装；作为文本唯一对外主方案。"""

    name = "text.tfidf-style-gpt2"
    version = "0.2.0-text-enhanced"

    def predict(self, sample: Sample) -> SignalSet:
        raw = super().predict(sample)
        text, _, _ = decode_text(sample.raw)
        return apply_text_safety(raw, text)
