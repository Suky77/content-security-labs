"""P0 Dummy 检测器（保留用于回归测试与 P0 演示复现）。

作用：
    P2 把默认检测路径换成真实模型后，P0 的契约测试与演示仍需要一个
    不依赖模型权重的稳定检测器。这里保留原始占位实现，并通过
    ``build_dummy_registry()`` 显式选择，避免 P0 资料失效。

注意：
    这些分数由文件哈希生成，没有检测意义，不能用于实验结论。
"""

from __future__ import annotations

from core.input_adapter import decode_text
from core.schema import Modality, Sample, SignalSet
from detectors.dummy_utils import build_signal_set


class DummyTextDetector:
    """P0 文本占位检测器。"""

    modality = Modality.TEXT
    name = "text.dummy"
    version = "0.1.0-p0"

    def predict(self, sample: Sample) -> SignalSet:
        text, encoding, strict_ok = decode_text(sample.raw)
        unique_ratio = len(set(text)) / max(len(text), 1)
        line_count = text.count("\n") + 1 if text else 0
        observations = [
            f"字符数：{len(text)}",
            f"行数：{line_count}",
            f"不同字符占比：{unique_ratio:.3f}",
            f"文本编码：{encoding}{'' if strict_ok else '（含替换字符）'}",
            "P0 占位实现：不可用于真实内容鉴别",
        ]
        return build_signal_set(sample, self.name, self.version, observations)


class DummyImageDetector:
    """P0 图像占位检测器。"""

    modality = Modality.IMAGE
    name = "image.dummy"
    version = "0.1.0-p0"

    def predict(self, sample: Sample) -> SignalSet:
        quality = sample.quality
        dimensions = (
            f"{quality.width}×{quality.height}"
            if quality.width is not None and quality.height is not None
            else "未知"
        )
        observations = [
            f"尺寸：{dimensions}",
            f"文件大小：{sample.size_bytes} 字节",
            "P0 占位实现：不可用于真实内容鉴别",
        ]
        return build_signal_set(sample, self.name, self.version, observations)


class DummyAudioDetector:
    """P0 音频占位检测器（P3 由真实检测器取代，保留用于回归测试）。"""

    modality = Modality.AUDIO
    name = "audio.dummy"
    version = "0.1.0-p0"

    def predict(self, sample: Sample) -> SignalSet:
        quality = sample.quality
        duration = (
            f"{quality.duration_s:.2f}s"
            if quality.duration_s is not None else "未知"
        )
        sample_rate = (
            f"{quality.sample_rate} Hz" if quality.sample_rate else "未知"
        )
        observations = [
            f"时长：{duration}",
            f"采样率：{sample_rate}",
            f"声道数：{quality.channels if quality.channels is not None else '未知'}",
            "P0 占位实现：不可用于真实内容鉴别",
        ]
        return build_signal_set(sample, self.name, self.version, observations)


class DummyVideoDetector:
    """P0 视频占位检测器（P3 由真实检测器取代，保留用于回归测试）。"""

    modality = Modality.VIDEO
    name = "video.dummy"
    version = "0.1.0-p0"

    def predict(self, sample: Sample) -> SignalSet:
        observations = [
            f"容器扩展名：{sample.meta.get('suffix', '未知')}",
            f"MIME：{sample.meta.get('mime', '未知')}",
            f"文件大小：{sample.size_bytes} 字节",
            "P0 占位实现：不可用于真实内容鉴别",
        ]
        return build_signal_set(sample, self.name, self.version, observations)
