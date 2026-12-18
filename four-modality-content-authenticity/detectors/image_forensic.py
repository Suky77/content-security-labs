"""图像单模态对照基线：18 维取证特征 + ``forensic_std`` 线性头。

只读取 ``models/p2/image_model.joblib`` 的取证分支，不加载 CLIP。
仅用于与原“取证 + CLIP 平均”主方案对照，不进入默认自动路由。
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from core.errors import DetectorError
from core.schema import Modality, Sample, SignalSet
from stages.p2.image_features import forensic_features, standardize_image

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "p2" / "image_model.joblib"


class ImageForensicDetector:
    """纯取证对照基线：只加载 forensic_std，不加载 CLIP/PyTorch。"""

    modality = Modality.IMAGE
    name = "image.forensic-lr"
    version = "0.1.0-image-baseline"

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.exists():
            raise DetectorError(f"找不到图像模型 {path}")
        try:
            bundle = joblib.load(path)
            model = bundle["models"]["forensic_std"]
            self.classifier = model["clf"]
            self.scaler = model["scaler"]
            self.feature_names = list(bundle["forensic_names"])
            self.standard_size = int(bundle.get("standard_size", 256))
            self.jpeg_quality = int(bundle.get("jpeg_quality", 90))
            self.bundle_version = bundle.get("version")
        except Exception as exc:
            raise DetectorError(
                f"图像取证模型加载失败：{type(exc).__name__}: {exc}"
            ) from exc

    def _top_features(
        self, scaled: np.ndarray, coefficients: np.ndarray, limit: int = 5
    ) -> dict[str, list[dict[str, float | str]]]:
        contributions = scaled[0] * coefficients
        order = np.argsort(contributions)
        positive = [int(i) for i in order[::-1] if contributions[i] > 0][:limit]
        negative = [int(i) for i in order if contributions[i] < 0][:limit]
        render = lambda indexes: [
            {
                "feature": self.feature_names[i],
                "contribution": round(float(contributions[i]), 6),
            }
            for i in indexes
        ]
        return {"toward_ai": render(positive), "toward_human": render(negative)}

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
            features, _maps = forensic_features(standardized)
            scaled = self.scaler.transform(features.reshape(1, -1))
            probability = float(self.classifier.predict_proba(scaled)[0, 1])
            coefficients = np.asarray(self.classifier.coef_, dtype=float).reshape(-1)
            if coefficients.size != len(self.feature_names):
                raise ValueError("取证系数与特征名数量不一致")
            contributions = self._top_features(scaled, coefficients)
        except Exception as exc:
            raise DetectorError(
                f"图像取证推理失败：{sample.path.name}（{type(exc).__name__}: {exc}）"
            ) from exc

        warning = (
            "图像模型仅在原 GenImage GLIDE 域内评估；跨生成器泛化未验证，"
            "结果只作辅助线索，不代表可自动裁决"
        )
        clues = [
            f"图像取证基线（18 维经典特征 + 线性头）P(AI)={probability:.3f}",
            f"原始图像 {width}×{height} {original_format}；已统一为 "
            f"{self.standard_size}×{self.standard_size}、JPEG Q{self.jpeg_quality} 后取证",
            "仅使用 ELA、FFT、噪声残差、块效应与颜色统计，不加载 CLIP",
        ]
        if contributions["toward_ai"]:
            clues.append(
                "支持 AI 的主要取证特征："
                + "、".join(
                    f"{item['feature']}({item['contribution']:+.3f})"
                    for item in contributions["toward_ai"][:3]
                )
            )
        if contributions["toward_human"]:
            clues.append(
                "支持真实图像的主要特征："
                + "、".join(
                    f"{item['feature']}({item['contribution']:+.3f})"
                    for item in contributions["toward_human"][:3]
                )
            )

        return SignalSet(
            detector=self.name,
            detector_version=self.version,
            p_ai=probability,
            p_tamper=None,
            signals={"forensic_prob": probability},
            evidence={
                "model": self.bundle_version,
                "selected_method": "forensic_std",
                "model_role": "image_baseline",
                "training_domain": "GenImage GLIDE 对照图像",
                "standard_size": self.standard_size,
                "jpeg_quality": self.jpeg_quality,
                "original_width": width,
                "original_height": height,
                "original_format": original_format,
                "forensic_values": {
                    name: float(value)
                    for name, value in zip(self.feature_names, features)
                },
                "contributions": contributions,
            },
            text_clues=clues,
            quality_warnings=[*sample.quality.warnings, warning],
            notes=[
                "图像对照基线：仅 18 维经典取证特征 + forensic_std 线性头",
                "不加载 CLIP，不加载任何校准器；只作辅助线索",
            ],
            quality_flags={"advisory_only": True, "image_domain_unverified": True},
        )
