"""P2 推理封装：文本/图像最终模型的前向计算。

功能：
    把“特征计算 + 预处理器 + 分类头”收在一个函数里，供：
        - 检测器运行时调用；
        - 证据生成脚本调用；
        - 遮挡敏感性热图重复调用。

原理：
    文本与图像都保存三类子模型概率（TF-IDF / 统计 / 混合），
    主概率按训练阶段选出的 ``selected_method`` 决定；
    P3 的融合层可以继续使用这些子概率，而不需要重新训练。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from scipy import sparse

from stages.p2.image_features import (
    CLIPEncoder,
    forensic_features,
    standardize_image,
)
from stages.p2.text_features import style_features


def _positive_probability(clf, X) -> float:
    return float(clf.predict_proba(X)[0, 1])


def text_probabilities(text: str, bundle: dict[str, Any], scorer) -> dict[str, Any]:
    """计算文本各子模型概率与证据所需的特征。"""
    style = style_features(text)
    gpt2_result = scorer.score(text)
    gpt2_features = gpt2_result["features"]
    stats = np.hstack([style, gpt2_features]).reshape(1, -1)

    X_text = sparse.hstack([
        bundle["word_vectorizer"].transform([text]),
        bundle["char_vectorizer"].transform([text]),
    ]).tocsr()
    X_stats = bundle["stats_scaler"].transform(stats)
    X_combined = sparse.hstack([X_text, sparse.csr_matrix(X_stats)]).tocsr()

    probabilities = {
        "tfidf_prob": _positive_probability(bundle["tfidf_clf"], X_text),
        "statistical_prob": _positive_probability(bundle["stats_clf"], X_stats),
        "combined_prob": _positive_probability(bundle["combined_clf"], X_combined),
    }
    method = bundle.get("selected_method", "combined")
    p_ai = probabilities.get({
        "tfidf": "tfidf_prob",
        "style_gpt2": "statistical_prob",
        "combined": "combined_prob",
    }.get(method, "combined_prob"), probabilities["combined_prob"])

    return {
        "p_ai": float(p_ai),
        "probabilities": probabilities,
        "style_features": style,
        "gpt2_features": gpt2_features,
        "gpt2_result": gpt2_result,
        "X_text": X_text,
        "X_stats": X_stats,
    }


def _image_branch_probabilities(
    forensic: np.ndarray,
    clip: np.ndarray,
    bundle: dict[str, Any],
) -> dict[str, float]:
    models = bundle["models"]
    X_forensic = forensic.reshape(1, -1)
    X_clip = clip.reshape(1, -1)
    X_hybrid = np.hstack([X_forensic, X_clip])
    return {
        "forensic_prob": _positive_probability(
            models["forensic_std"]["clf"],
            models["forensic_std"]["scaler"].transform(X_forensic),
        ),
        "clip_prob": _positive_probability(
            models["clip_std"]["clf"],
            models["clip_std"]["scaler"].transform(X_clip),
        ),
        "hybrid_prob": _positive_probability(
            models["hybrid_std"]["clf"],
            models["hybrid_std"]["scaler"].transform(X_hybrid),
        ),
    }


def image_probabilities(
    image,
    bundle: dict[str, Any],
    encoder: CLIPEncoder,
) -> dict[str, Any]:
    """计算标准化图像的各子模型概率。"""
    size = int(bundle.get("standard_size", 256))
    quality = int(bundle.get("jpeg_quality", 90))
    standardized = standardize_image(image, size=size, quality=quality)
    forensic, maps = forensic_features(standardized)
    clip = encoder.encode([standardized])[0]

    probabilities = _image_branch_probabilities(forensic, clip, bundle)
    method = bundle.get("selected_method", "hybrid_std")
    p_ai = {
        "forensic_std": probabilities["forensic_prob"],
        "clip_std": probabilities["clip_prob"],
        "hybrid_std": probabilities["hybrid_prob"],
    }.get(method, probabilities["hybrid_prob"])

    return {
        "p_ai": float(p_ai),
        "probabilities": probabilities,
        "standardized": standardized,
        "forensic": forensic,
        "clip": clip,
        "maps": maps,
    }


def occlusion_map(
    image,
    bundle: dict[str, Any],
    encoder: CLIPEncoder,
    grid: int = 8,
) -> np.ndarray:
    """遮挡敏感性热图。

    做法：把 256×256 图像切成 grid×grid 个块，逐块用灰色遮挡，
    重新标准化并计算混合模型 P(AI)；热图值 = 原始概率 − 遮挡后概率。
    值越大，说明该区域越支持“AI”判定。

    这是模型无关的可解释性方法；CLIP ViT 没有卷积特征图，标准 Grad-CAM
    不适用，因此用遮挡热图作为等价的分块证据。
    """
    size = int(bundle.get("standard_size", 256))
    quality = int(bundle.get("jpeg_quality", 90))
    base_std = standardize_image(image, size=size, quality=quality)
    base = image_probabilities(image, bundle, encoder)
    base_prob = base["p_ai"]

    patch = max(1, size // grid)
    occluded_pixels = []
    base_pixels = np.asarray(base_std).copy()
    for row in range(grid):
        for col in range(grid):
            pixels = base_pixels.copy()
            y0, y1 = row * patch, min((row + 1) * patch, size)
            x0, x1 = col * patch, min((col + 1) * patch, size)
            pixels[y0:y1, x0:x1, :] = 128
            occluded_pixels.append(pixels)

    standardized = []
    forensics = []
    for pixels in occluded_pixels:
        occluded = Image.fromarray(pixels.astype(np.uint8))
        std = standardize_image(occluded, size=size, quality=quality)
        standardized.append(std)
        feature, _ = forensic_features(std)
        forensics.append(feature)

    clip_features = encoder.encode(standardized)
    models = bundle["models"]
    hybrid_model = models["hybrid_std"]
    drops = []
    for forensic, clip in zip(forensics, clip_features):
        X = np.hstack([forensic, clip]).reshape(1, -1)
        prob = _positive_probability(
            hybrid_model["clf"], hybrid_model["scaler"].transform(X)
        )
        drops.append(base_prob - prob)

    return np.asarray(drops, dtype=np.float32).reshape(grid, grid)
