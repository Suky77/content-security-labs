"""图像单模态唯一主方案：原 forensic_std + clip_std 等权平均。

保留原域内有效的两路互补信号，不调用未采用的 hybrid 头，不加载旧等渗
校准器。输入统一为 256×256、JPEG Q90；CLIP 仅做冻结特征提取。
仅提供辅助线索，不自动通过或拦截。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image

from core.errors import DetectorError
from core.schema import Modality, Sample, SignalSet
from stages.p2.image_features import CLIPEncoder, forensic_features, standardize_image

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "p2" / "image_model.joblib"


class ImagePrimaryDetector:
    """原“取证 + CLIP 平均”图像主方案；identity 校准、仅辅助复核。"""

    modality = Modality.IMAGE
    name = "image.forensics-clip"
    version = "0.3.0-image-primary"

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.exists():
            raise DetectorError(f"找不到图像模型 {path}")
        try:
            bundle = joblib.load(path)
            models = bundle["models"]
            self.forensic_model = models["forensic_std"]
            self.clip_model = models["clip_std"]
            self.feature_names = list(bundle["forensic_names"])
            self.standard_size = int(bundle.get("standard_size", 256))
            self.jpeg_quality = int(bundle.get("jpeg_quality", 90))
            self.bundle_version = bundle.get("version")
        except Exception as exc:
            raise DetectorError(
                f"图像主方案模型加载失败：{type(exc).__name__}: {exc}"
            ) from exc
        try:
            self.encoder = CLIPEncoder(
                str(bundle.get("clip_model", "openai/clip-vit-base-patch32"))
            )
        except Exception as exc:
            raise DetectorError(
                "CLIP 骨干不可用；请准备已有缓存或切换 image_baseline。"
                f"（{type(exc).__name__}: {exc}）"
            ) from exc

    @staticmethod
    def _probability(model: dict[str, Any], features: np.ndarray) -> tuple[float, np.ndarray]:
        scaled = model["scaler"].transform(features.reshape(1, -1))
        probability = float(model["clf"].predict_proba(scaled)[0, 1])
        return probability, scaled

    def _forensic_contributions(
        self, scaled: np.ndarray
    ) -> dict[str, list[dict[str, Any]]]:
        classifier = self.forensic_model["clf"]
        coefficients = np.asarray(classifier.coef_, dtype=float).reshape(-1)
        contributions = scaled[0] * coefficients
        order = np.argsort(contributions)
        def render(indexes: list[int]) -> list[dict[str, Any]]:
            return [
                {
                    "feature": self.feature_names[i],
                    "contribution": round(float(contributions[i]), 6),
                }
                for i in indexes
            ]
        return {
            "toward_ai": render([int(i) for i in order[::-1] if contributions[i] > 0][:4]),
            "toward_human": render([int(i) for i in order if contributions[i] < 0][:4]),
        }

    def predict(self, sample: Sample) -> SignalSet:
        try:
            with Image.open(sample.path) as image:
                original_format = image.format or "unknown"
                width, height = image.size
                rgb = image.convert("RGB").copy()
        except Exception as exc:
            raise DetectorError(
                f"图像读取失败：{sample.path.name}（{exc}）"
            ) from exc

        try:
            standardized = standardize_image(
                rgb, size=self.standard_size, quality=self.jpeg_quality
            )
            forensic, _maps = forensic_features(standardized)
            clip_embedding = self.encoder.encode([standardized])[0]
            forensic_prob, forensic_scaled = self._probability(self.forensic_model, forensic)
            clip_prob, _ = self._probability(self.clip_model, clip_embedding)
            p_ai = 0.5 * (forensic_prob + clip_prob)
            contributions = self._forensic_contributions(forensic_scaled)
        except Exception as exc:
            raise DetectorError(
                f"图像主方案推理失败：{sample.path.name}（{type(exc).__name__}: {exc}）"
            ) from exc

        warning = (
            "图像主方案仅在原 GenImage GLIDE 域内评估；自采新生成器未见可靠泛化，"
            "结果只作辅助线索，不代表可自动裁决"
        )
        clues = [
            f"图像主方案（18 维取证 + CLIP 等权平均）P(AI)={p_ai:.3f}",
            f"取证分支={forensic_prob:.3f}，CLIP 分支={clip_prob:.3f}",
            f"原始图像 {width}×{height} {original_format}；已统一为 "
            f"{self.standard_size}×{self.standard_size}、JPEG Q{self.jpeg_quality}",
            "不加载旧 hybrid 头，不使用旧等渗校准器",
            "跨生成器泛化未验证；当前只作人工复核线索，不自动通过或拦截",
        ]
        if contributions["toward_ai"]:
            clues.append(
                "取证分支支持 AI 的主要特征："
                + "、".join(
                    f"{item['feature']}({item['contribution']:+.3f})"
                    for item in contributions["toward_ai"][:3]
                )
            )
        if contributions["toward_human"]:
            clues.append(
                "取证分支支持真实图像的主要特征："
                + "、".join(
                    f"{item['feature']}({item['contribution']:+.3f})"
                    for item in contributions["toward_human"][:3]
                )
            )

        return SignalSet(
            detector=self.name,
            detector_version=self.version,
            p_ai=float(p_ai),
            p_tamper=None,
            signals={
                "forensic_prob": float(forensic_prob),
                "clip_prob": float(clip_prob),
                "average_prob": float(p_ai),
            },
            evidence={
                "model": self.bundle_version,
                "selected_method": "average(forensic_std,clip_std)",
                "model_role": "image_primary",
                "training_domain": "GenImage GLIDE 对照图像（域内实验）",
                "standard_size": self.standard_size,
                "jpeg_quality": self.jpeg_quality,
                "original_width": width,
                "original_height": height,
                "original_format": original_format,
                "forensic_values": {
                    name: float(value)
                    for name, value in zip(self.feature_names, forensic)
                },
                "forensic_contributions": contributions,
            },
            text_clues=clues,
            quality_warnings=[*sample.quality.warnings, warning],
            notes=[
                "图像唯一主方案：原取证与 CLIP 子模型等权平均，不调用 hybrid 头",
                "identity 校准；不沿用域外失效的旧等渗校准器",
                "所有输出均为辅助线索，不自动通过或拦截",
            ],
            quality_flags={"advisory_only": True, "image_domain_unverified": True},
        )
