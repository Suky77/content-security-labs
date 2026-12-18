"""最终单文件检测器的装配点。

默认 ``auto``：按输入模态懒加载四个主方案之一，一次只实例化所需模型。
显式模式用于调试/内部对照：
    text / text_baseline
    image / image_baseline
    video / video_baseline
    audio / audio_baseline
``dummy`` 仅用于测试和链路冒烟，没有检测意义。
"""
from __future__ import annotations

import importlib
import os

from core.registry import DetectorRegistry
from core.schema import Modality
from detectors.dummy import (
    DummyAudioDetector,
    DummyImageDetector,
    DummyTextDetector,
    DummyVideoDetector,
)

_MODE_SPEC = {
    "text": ("detectors.text_enhanced", "TextEnhancedDetector"),
    "text_baseline": ("detectors.text_tfidf", "TextTFIDFDetector"),
    "image": ("detectors.image_primary", "ImagePrimaryDetector"),
    "image_baseline": ("detectors.image_forensic", "ImageForensicDetector"),
    "video": ("detectors.video_primary", "VideoPrimaryDetector"),
    "video_baseline": ("detectors.video_primary", "VideoClipBaselineDetector"),
    "audio": ("detectors.audio_primary", "AudioPrimaryDetector"),
    "audio_baseline": ("detectors.audio_primary", "AudioDSPBaselineDetector"),
}
_AUTO_SPEC = {
    Modality.TEXT: _MODE_SPEC["text"],
    Modality.IMAGE: _MODE_SPEC["image"],
    Modality.VIDEO: _MODE_SPEC["video"],
    Modality.AUDIO: _MODE_SPEC["audio"],
}


def _load_class(spec: tuple[str, str]):
    module_name, attribute = spec
    return getattr(importlib.import_module(module_name), attribute)


def build_dummy_registry() -> DetectorRegistry:
    """四个占位检测器；仅用于测试和链路冒烟。"""
    registry = DetectorRegistry()
    registry.register(DummyTextDetector())
    registry.register(DummyImageDetector())
    registry.register(DummyAudioDetector())
    registry.register(DummyVideoDetector())
    return registry


def build_default_registry(mode: str | None = None) -> DetectorRegistry:
    """构建最终检测器注册表。

    默认 auto 只登记构造器；输入到达并识别出模态后，才加载该模态主方案。
    主方案和基线分别独立注册，基线不进入自动路由。
    """
    selected = mode or os.environ.get("MMDET_DETECTOR_MODE", "auto")
    if selected == "dummy":
        return build_dummy_registry()
    if selected == "auto":
        registry = DetectorRegistry()
        for modality, spec in _AUTO_SPEC.items():
            registry.register_lazy(
                modality,
                lambda spec=spec: _load_class(spec)(),
            )
        return registry
    if selected not in _MODE_SPEC:
        options = "、".join(["auto", *_MODE_SPEC, "dummy"])
        raise ValueError(f"未知的检测器模式 {selected!r}；可选：{options}")
    registry = DetectorRegistry()
    registry.register(_load_class(_MODE_SPEC[selected])())
    return registry


def __getattr__(name: str):
    """按需导出当前有效的检测器类。"""
    for _, spec in _MODE_SPEC.items():
        if name == spec[1]:
            value = _load_class(spec)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DummyAudioDetector",
    "DummyImageDetector",
    "DummyTextDetector",
    "DummyVideoDetector",
    "TextEnhancedDetector",
    "TextTFIDFDetector",
    "ImagePrimaryDetector",
    "ImageForensicDetector",
    "VideoPrimaryDetector",
    "VideoClipBaselineDetector",
    "AudioPrimaryDetector",
    "AudioDSPBaselineDetector",
    "build_default_registry",
    "build_dummy_registry",
]
