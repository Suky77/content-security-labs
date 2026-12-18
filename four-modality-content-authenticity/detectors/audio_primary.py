"""音频单模态主方案与对照基线。

主方案只使用冻结 wav2vec2-base 文件级嵌入 + 原线性头；基线只使用 DSP
统计 + 原线性头。两者均使用 identity 校准、只输出辅助线索。
音频模型只在原 SecureAudio 域内评估，自采跨域表现弱。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from core.config import PROJECT_ROOT  # noqa: F401  先导入以设置离线 HF 环境
from core.errors import DetectorError
from core.schema import Modality, Sample, SignalSet
from stages.p3.audio_features import AudioFeatureExtractor

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "p3" / "audio_model.joblib"


class _AudioBase:
    modality = Modality.AUDIO

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.exists():
            raise DetectorError(f"找不到音频模型 {path}")
        try:
            self.bundle = joblib.load(path)
        except Exception as exc:
            raise DetectorError(
                f"音频模型加载失败：{type(exc).__name__}: {exc}"
            ) from exc

    def _probability(self, name: str, vector: np.ndarray) -> float:
        """只用当前模式的线性头，不计算未保留的音频分支。"""
        model = self.bundle["models"][name]
        x = model["scaler"].transform(np.atleast_2d(np.asarray(vector, dtype=np.float32)))
        return float(model["clf"].predict_proba(x)[0, 1])

    def _domain_warning(self) -> str:
        return (
            "音频模型仅在原 SecureAudio 域内评估；自采跨域样本上仅保留弱排序"
            "或方向不稳，不是通用语音深伪检测器。结果只作辅助线索，"
            "不代表可自动裁决。"
        )

    def _warnings(self, sample: Sample, result: dict[str, Any]) -> list[str]:
        warnings = list(sample.quality.warnings)
        duration = float(result["meta"]["duration_s"])
        if duration < 4.0:
            warnings.append(
                f"音频仅 {duration:.2f}s，窗口数 {result['meta']['n_windows']}，"
                "跨窗口统计的稳定性有限"
            )
        warnings.append(self._domain_warning())
        return warnings


class AudioPrimaryDetector(_AudioBase):
    """音频唯一对外主方案：冻结 wav2vec2-base 嵌入 + 原线性头。"""

    name = "audio.wav2vec-linear"
    version = "0.4.0-audio-primary"

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
    ) -> None:
        super().__init__(model_path)
        self.extractor = AudioFeatureExtractor(
            wav2vec_model=str(self.bundle.get("wav2vec_model", "facebook/wav2vec2-base")),
            allow_wav2vec=True,
        )
        if not self.extractor.wav2vec_available:
            raise DetectorError(
                "wav2vec2 权重/依赖不可用，音频主方案不能以 DSP 冒充；"
                f"原因：{self.extractor.wav2vec_error}"
            )

    def predict(self, sample: Sample) -> SignalSet:
        try:
            result = self.extractor.extract(sample.path)
        except Exception as exc:
            raise DetectorError(
                f"音频读取/特征提取失败：{sample.path.name}（{exc}）"
            ) from exc
        wav2vec = result.get("wav2vec")
        if wav2vec is None:
            raise DetectorError("音频主方案未得到 wav2vec2 特征，拒绝静默降级")
        try:
            probability = self._probability("wav2vec", wav2vec)
        except Exception as exc:
            raise DetectorError(
                f"音频主方案推理失败：{type(exc).__name__}: {exc}"
            ) from exc

        meta = result["meta"]
        duration = float(meta["duration_s"])
        n_windows = int(meta["n_windows"])
        warnings = self._warnings(sample, result)
        clues = [
            f"音频主方案（冻结 wav2vec2 + 线性头）P(AI)={probability:.3f}",
            f"时长 {duration:.2f}s，共 {n_windows} 个 2s 窗口（50% 重叠）",
            f"wav2vec2 嵌入 L2 范数={float(np.linalg.norm(wav2vec)):.2f}",
            "不融合 DSP/组合分支，不加载旧等渗校准器；只作人工复核线索",
        ]
        return SignalSet(
            detector=self.name,
            detector_version=self.version,
            p_ai=probability,
            p_tamper=None,
            signals={"wav2vec_prob": probability},
            evidence={
                "model": self.bundle.get("version"),
                "selected_method": "wav2vec",
                "model_role": "audio_primary",
                "training_domain": "SecureAudio（原始公开音频基准）",
                "duration_s": duration,
                "n_windows": n_windows,
                "window_seconds": self.bundle.get("window_seconds"),
                "hop_seconds": self.bundle.get("hop_seconds"),
                "wav2vec_available": True,
                "wav2vec_dim": int(np.asarray(wav2vec).size),
                "wav2vec_l2_norm": float(np.linalg.norm(wav2vec)),
            },
            text_clues=clues,
            quality_warnings=warnings,
            notes=[
                "音频唯一主方案：冻结 wav2vec2-base 文件级嵌入 + 原线性头",
                "不加载 DSP/组合决策；identity 校准；无旧等渗校准",
                "仅原 SecureAudio 域内评估；域外表现弱，仅转人工复核",
            ],
            quality_flags={"advisory_only": True, "audio_domain_unverified": True},
        )


class AudioDSPBaselineDetector(_AudioBase):
    """纯对照基线：只使用 29 维 DSP 统计聚合 + 原线性头。"""

    name = "audio.dsp-lr"
    version = "0.1.0-audio-baseline"

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        super().__init__(model_path)
        self.extractor = AudioFeatureExtractor(allow_wav2vec=False)

    def predict(self, sample: Sample) -> SignalSet:
        try:
            result = self.extractor.extract(sample.path)
            probability = self._probability("dsp", result["dsp"])
        except Exception as exc:
            raise DetectorError(
                f"音频 DSP 基线推理失败：{sample.path.name}（{exc}）"
            ) from exc
        meta = result["meta"]
        duration = float(meta["duration_s"])
        n_windows = int(meta["n_windows"])
        return SignalSet(
            detector=self.name,
            detector_version=self.version,
            p_ai=probability,
            p_tamper=None,
            signals={"dsp_prob": probability},
            evidence={
                "model": self.bundle.get("version"),
                "selected_method": "dsp",
                "model_role": "audio_baseline",
                "training_domain": "SecureAudio（原始公开音频基准）",
                "duration_s": duration,
                "n_windows": n_windows,
                "window_seconds": self.bundle.get("window_seconds"),
                "hop_seconds": self.bundle.get("hop_seconds"),
            },
            text_clues=[
                f"音频对照基线（DSP + 线性头）P(AI)={probability:.3f}",
                "不使用 wav2vec2，不加载旧等渗校准；只作内部对照",
            ],
            quality_warnings=self._warnings(sample, result),
            notes=[
                "音频对照基线：仅 29 维 DSP 统计均值/标准差 + 原线性头",
                "不是第二套对外方案，不进入默认自动路由",
            ],
            quality_flags={"advisory_only": True, "audio_domain_unverified": True},
        )
