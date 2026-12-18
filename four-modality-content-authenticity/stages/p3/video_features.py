"""P3 视频特征：1 fps 抽帧 + 帧级取证 + 时序聚合。

功能：
    - ``load_video_frames``：用 OpenCV 按 1 fps 抽帧（最多 32 帧），
      统一 256×256 + JPEG Q90 后返回；
    - ``frame_feature_matrix``：复用 P2 的 18 维取证特征（ELA/FFT/噪声/
      块效应/颜色），并补充帧间差异、清晰度与亮度统计；
    - ``aggregate_frame_matrix``：帧特征的均值/标准差/中位数/最小/最大；
    - ``VideoFeatureExtractor``：训练与推理共用的唯一入口。

原理：
    视频深伪的线索同时存在于两个层面：
        1. 单帧层面：换脸区域的纹理、噪声与压缩痕迹（复用 P2 取证）；
        2. 时序层面：真人视频相邻帧变化平滑、清晰度与亮度连续，而拼接/
           逐帧生成常出现帧间跳变或局部闪烁。
    因此文件级特征 = 帧特征的分布统计 + 时序统计；这样即使不训练时序
    神经网络，也能用可解释特征捕捉“不自然的时间连续性”。

作用：
    支撑“先轻量试水”的视频方案；若 5 折结果明显不足，再在同一接口上
    追加 CLIP 帧嵌入，而不改动评测与证据流程。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from stages.p2.image_features import (
    FORENSIC_NAMES,
    CLIPEncoder,
    forensic_features,
    standardize_image,
)

TARGET_FPS = 1.0
MAX_FRAMES = 32
STANDARD_SIZE = 256
JPEG_QUALITY = 90

AGGREGATIONS = ["mean", "std", "median", "min", "max"]
FRAME_AGG_NAMES = [
    f"{name}_{aggregation}"
    for aggregation in AGGREGATIONS
    for name in FORENSIC_NAMES
]
TEMPORAL_NAMES = [
    "frame_diff_mean",
    "frame_diff_std",
    "laplacian_mean",
    "laplacian_std",
    "brightness_mean",
    "brightness_std",
]
VIDEO_STAT_NAMES = FRAME_AGG_NAMES + TEMPORAL_NAMES


def load_video_frames(
    path: str | os.PathLike[str],
    target_fps: float = TARGET_FPS,
    max_frames: int = MAX_FRAMES,
    keep_previews: bool = False,
) -> dict[str, Any]:
    """按目标帧率抽帧，返回标准化后的 PIL 图像与时间戳。

    说明：
        - 顺序读帧再按步长取样，避免 ``CAP_PROP_POS_FRAMES`` 在部分容器上
          定位不准。
    """
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"无法打开视频：{path}")

    native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    if native_fps <= 0:
        native_fps = 30.0
    step = max(1, int(round(native_fps / max(target_fps, 1e-6))))
    duration = frame_count / native_fps if frame_count else 0.0

    images: list[Image.Image] = []
    previews: list[Image.Image] = []
    times: list[float] = []
    index = 0
    try:
        while len(images) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                standardized = standardize_image(
                    Image.fromarray(rgb),
                    size=STANDARD_SIZE,
                    quality=JPEG_QUALITY,
                )
                images.append(standardized)
                times.append(index / native_fps)
                if keep_previews:
                    previews.append(standardized.copy())
            index += 1
    finally:
        capture.release()

    if not images:
        raise ValueError(f"视频未能抽出任何帧：{path}")

    return {
        "images": images,
        "previews": previews,
        "times_s": times,
        "native_fps": native_fps,
        "duration_s": duration,
    }


def frame_feature_matrix(
    images: list[Image.Image],
) -> tuple[np.ndarray, np.ndarray]:
    """计算逐帧取证特征与时序统计。

    Returns:
        (帧特征矩阵 [N, 18], 时序特征向量 [6])
    """
    rows: list[np.ndarray] = []
    diffs: list[float] = []
    laplacians: list[float] = []
    brightness: list[float] = []
    previous: np.ndarray | None = None

    for image in images:
        features, _ = forensic_features(image)
        rows.append(np.asarray(features, dtype=np.float32))

        gray = np.asarray(image.convert("L"), dtype=np.float32)
        laplacians.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
        brightness.append(float(gray.mean() / 255.0))
        if previous is not None and previous.shape == gray.shape:
            diffs.append(float(np.abs(gray - previous).mean() / 255.0))
        previous = gray

    temporal = np.array([
        float(np.mean(diffs)) if diffs else 0.0,
        float(np.std(diffs)) if diffs else 0.0,
        float(np.mean(laplacians)),
        float(np.std(laplacians)),
        float(np.mean(brightness)),
        float(np.std(brightness)),
    ], dtype=np.float32)
    return np.vstack(rows).astype(np.float32), temporal


def aggregate_frame_matrix(frames: np.ndarray) -> np.ndarray:
    """把 [N, 18] 帧特征聚合为 [90] 的分布统计。"""
    values = np.atleast_2d(np.asarray(frames, dtype=np.float32))
    statistics = [
        values.mean(axis=0),
        values.std(axis=0),
        np.median(values, axis=0),
        values.min(axis=0),
        values.max(axis=0),
    ]
    return np.hstack(statistics).astype(np.float32)


def aggregate_frame_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """帧级概率 → 文件级 [mean, median, max, std]。"""
    values = np.asarray(probabilities, dtype=np.float32)
    return np.array([
        float(values.mean()),
        float(np.median(values)),
        float(values.max()),
        float(values.std()),
    ], dtype=np.float32)


def aggregate_clip_matrix(clip_frames: np.ndarray) -> np.ndarray:
    """CLIP 帧嵌入 → 文件级 [mean, std]（1024 维，交给 PCA 降维）。"""
    values = np.atleast_2d(np.asarray(clip_frames, dtype=np.float32))
    return np.hstack([values.mean(axis=0), values.std(axis=0)]).astype(
        np.float32
    )


class VideoFeatureExtractor:
    """视频特征提取门面。

    ``allow_clip=True`` 时同时提取冻结 CLIP ViT-B/32 的逐帧嵌入：
    纯取证特征在 UADFV 上区分力接近随机（P3 第 3 步实测定量），
    因此按预定方案追加语义嵌入；CLIP 权重已在 P2 缓存，不额外下载。
    """

    def __init__(
        self,
        target_fps: float = TARGET_FPS,
        max_frames: int = MAX_FRAMES,
        allow_clip: bool = True,
    ) -> None:
        self.target_fps = target_fps
        self.max_frames = max_frames
        self.allow_clip = allow_clip
        self._clip: CLIPEncoder | None = None
        self.clip_error: str | None = None

    def _clip_encoder(self) -> CLIPEncoder | None:
        """按需加载 CLIP，避免只看视频时长等场景付出加载成本。"""
        if not self.allow_clip:
            return None
        if self._clip is None and self.clip_error is None:
            try:
                self._clip = CLIPEncoder()
            except Exception as exc:
                self.clip_error = f"{type(exc).__name__}: {exc}"
        return self._clip

    def extract(
        self,
        path: str | os.PathLike[str],
        keep_previews: bool = False,
    ) -> dict[str, Any]:
        """抽取帧、计算帧级/时序/文件级特征与可选的 CLIP 嵌入。"""
        loaded = load_video_frames(
            path,
            target_fps=self.target_fps,
            max_frames=self.max_frames,
            keep_previews=keep_previews,
        )
        frames, temporal = frame_feature_matrix(loaded["images"])
        stat = np.hstack([aggregate_frame_matrix(frames), temporal]).astype(
            np.float32
        )

        clip_frames = None
        encoder = self._clip_encoder()
        if encoder is not None:
            clip_frames = encoder.encode(loaded["images"], batch_size=16)

        return {
            "frames": frames,
            "clip_frames": clip_frames,
            "previews": loaded["previews"],
            "times_s": loaded["times_s"],
            "temporal": temporal,
            "stat": stat,
            "meta": {
                "duration_s": round(float(loaded["duration_s"]), 3),
                "native_fps": round(float(loaded["native_fps"]), 3),
                "n_frames": len(frames),
                "target_fps": self.target_fps,
                "max_frames": self.max_frames,
            },
            "clip_available": clip_frames is not None,
            "clip_error": self.clip_error,
        }
