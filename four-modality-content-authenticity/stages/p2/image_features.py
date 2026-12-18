"""图像特征：经典取证特征 + 冻结 CLIP 嵌入。

功能：
    - ``standardize_image``：统一 resize 到 256×256 并转 JPEG Q90；
    - ``forensic_features``：ELA、FFT 高频统计、噪声残差、块效应、颜色/饱和度/熵；
    - ``CLIPEncoder``：用冻结的 CLIP ViT-B/32 提取 512 维语义特征；
    - 同时返回 ELA/FFT 图，供证据层保存。

原理：
    P1 发现图像存在分辨率与格式偏差（AI 为 256×256 PNG，真实多为 JPEG 且尺寸不一）。
    因此 P2 设置两种条件：
        raw    ：在原图上计算，保留原始取证线索，但也包含分辨率/格式捷径；
        std    ：统一 256×256 + JPEG Q90 后计算，消除尺寸/格式差异，用于主模型。
    ELA：把图像重新压缩为 JPEG，取前后差异；差异分布反映压缩/生成痕迹。
    FFT：高频能量比、谱峰、径向斜率；生成模型的棋盘/网格伪影可能形成异常峰。
    CLIP：冻结骨干 + 线性头，利用语义/纹理表征，不参与反向传播。

作用：
    为图像检测器提供低层取证与高层语义两类互补特征，并生成可解释证据。
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import kurtosis

FORENSIC_NAMES = [
    "ela_mean",
    "ela_std",
    "ela_p95",
    "ela_p99",
    "ela_high_frac",
    "fft_high_ratio",
    "fft_mid_ratio",
    "fft_peak_ratio",
    "fft_centroid",
    "fft_slope",
    "noise_std",
    "noise_kurtosis",
    "blockiness",
    "color_corr_rg",
    "color_corr_rb",
    "saturation_mean",
    "saturation_std",
    "entropy",
]

RESOLUTION_NAMES = ["width", "height", "aspect", "log_pixels"]
FORMAT_NAMES = ["is_png", "is_jpeg", "is_other"]


def load_rgb(path: str | Path) -> Image.Image:
    """读取图片并统一为 RGB；单独函数便于测试与复用。"""
    with Image.open(path) as image:
        return image.convert("RGB")


def standardize_image(image: Image.Image, size: int = 256, quality: int = 90) -> Image.Image:
    """统一尺寸与容器格式，消除分辨率/格式捷径。

    注意：这是“对照条件”的标准输入，会牺牲原始压缩历史；
    报告的 raw 条件仍保留原图，用于观察取证线索。
    """
    resized = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as recompressed:
        return recompressed.convert("RGB").copy()


def _ela(image: Image.Image, quality: int = 90) -> tuple[np.ndarray, np.ndarray]:
    """返回 ELA 灰度差异图（0–255）与 RGB 差异。"""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as recompressed:
        original = np.asarray(image.convert("RGB"), dtype=np.float32)
        compressed = np.asarray(recompressed.convert("RGB"), dtype=np.float32)
    diff = np.abs(original - compressed)
    gray = diff.max(axis=2)
    scaled = np.clip(gray * 15.0, 0, 255).astype(np.uint8)  # 放大便于观察
    return scaled, diff


def _fft(image: Image.Image, size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回对数幅度谱、归一化谱图与径向平均曲线。"""
    gray = np.asarray(
        image.convert("L").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log1p(np.abs(spectrum))
    normalized = (magnitude - magnitude.min()) / (np.ptp(magnitude) + 1e-6)

    center = size // 2
    y, x = np.ogrid[:size, :size]
    radius = np.sqrt((x - center) ** 2 + (y - center) ** 2)
    max_radius = center
    bins = np.linspace(0, max_radius, 64)
    indices = np.digitize(radius, bins) - 1
    radial = np.zeros(len(bins) - 1, dtype=np.float32)
    for index in range(len(bins) - 1):
        mask = indices == index
        if mask.any():
            radial[index] = magnitude[mask].mean()
    return normalized, radial, radius


def forensic_features(image: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
    """计算 18 维经典取证特征，并返回 ELA/FFT 可视化所需数组。"""
    ela_map, ela_diff = _ela(image)
    ela_values = ela_diff.max(axis=2).ravel()
    fft_norm, radial, radius = _fft(image)
    gray = np.asarray(image.convert("L"), dtype=np.float32)

    # 噪声残差：灰度减高斯模糊
    blurred = ndimage.gaussian_filter(gray, sigma=1.0)
    residual = gray - blurred
    noise_std = float(residual.std())
    noise_kurt = float(kurtosis(residual.ravel(), fisher=False, bias=False))

    # JPEG 8×8 块效应：块边界梯度 / 非边界梯度
    horizontal = np.abs(np.diff(gray, axis=1))
    block_cols = horizontal[:, 7::8].mean() if horizontal.shape[1] > 7 else horizontal.mean()
    other_cols = horizontal.mean()
    blockiness = float(block_cols / (other_cols + 1e-6))

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    corr_rg = float(np.corrcoef(rgb[:, :, 0].ravel(), rgb[:, :, 1].ravel())[0, 1])
    corr_rb = float(np.corrcoef(rgb[:, :, 0].ravel(), rgb[:, :, 2].ravel())[0, 1])
    corr_rg = 0.0 if np.isnan(corr_rg) else corr_rg
    corr_rb = 0.0 if np.isnan(corr_rb) else corr_rb

    hsv = np.asarray(image.convert("HSV"), dtype=np.float32)
    saturation = hsv[:, :, 1] / 255.0
    hist, _ = np.histogram(gray, bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]
    entropy = float(-(hist * np.log2(hist)).sum())

    # 频域统计
    max_radius = radius.max()
    high_mask = radius > 0.25 * max_radius
    mid_mask = (radius > 0.10 * max_radius) & (radius <= 0.25 * max_radius)
    total_energy = np.abs(fft_norm).sum() + 1e-6
    high_ratio = float(np.abs(fft_norm)[high_mask].sum() / total_energy)
    mid_ratio = float(np.abs(fft_norm)[mid_mask].sum() / total_energy)
    peak_ratio = float(fft_norm.max() / (fft_norm.mean() + 1e-6))
    centroid = float((radius * np.abs(fft_norm)).sum() / total_energy)

    # 径向曲线线性拟合斜率（log 幅度 ~ 半径）
    try:
        slope = float(np.polyfit(
            np.linspace(0, 1, len(radial)),
            np.log1p(radial),
            1,
        )[0])
    except Exception:
        slope = 0.0

    features = np.asarray([
        float(ela_values.mean()),
        float(ela_values.std()),
        float(np.percentile(ela_values, 95)),
        float(np.percentile(ela_values, 99)),
        float(np.mean(ela_values > 10.0)),
        high_ratio,
        mid_ratio,
        peak_ratio,
        centroid / max_radius,
        slope,
        noise_std,
        noise_kurt,
        blockiness,
        corr_rg,
        corr_rb,
        float(saturation.mean()),
        float(saturation.std()),
        entropy,
    ], dtype=np.float32)

    maps = {
        "ela": ela_map,
        "fft": (fft_norm * 255).astype(np.uint8),
        "radial": radial,
    }
    return features, maps


def resolution_features(image: Image.Image) -> np.ndarray:
    """分辨率-only 基线的输入特征，用于量化尺寸捷径。"""
    width, height = image.size
    return np.asarray([
        width, height, width / max(height, 1), np.log(max(width * height, 1)),
    ], dtype=np.float32)


def format_features(path: str | Path) -> np.ndarray:
    """格式-only 基线：PNG/JPEG/其他。"""
    suffix = Path(path).suffix.lower()
    return np.asarray([
        1.0 if suffix in {".png"} else 0.0,
        1.0 if suffix in {".jpg", ".jpeg"} else 0.0,
        1.0 if suffix not in {".png", ".jpg", ".jpeg"} else 0.0,
    ], dtype=np.float32)


class CLIPEncoder:
    """冻结 CLIP ViT-B/32 图像编码器。

    只做前向特征提取；线性分类头在 sklearn 中训练。
    输出做 L2 归一化，便于不同图像之间比较。
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        import torch
        from transformers import CLIPImageProcessor, CLIPModel

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        """批量编码，返回 [N, 512] 的归一化特征。"""
        outputs: list[np.ndarray] = []
        with self.torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = images[start:start + batch_size]
                inputs = self.processor(
                    images=batch, return_tensors="pt"
                )["pixel_values"].to(self.device)
                output = self.model.get_image_features(pixel_values=inputs)
                # transformers 5.x 返回 BaseModelOutputWithPooling；
                # pooler_output 是投影后的 512 维图像嵌入
                features = output.pooler_output
                features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                outputs.append(features.cpu().numpy().astype(np.float32))
        if not outputs:
            return np.zeros((0, 512), dtype=np.float32)
        return np.concatenate(outputs, axis=0)
