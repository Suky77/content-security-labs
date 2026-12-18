"""视频单模态主方案与对照基线。

主方案：P3 ``stats + clip_prob + frame_prob`` 三路概率在 logit 空间按原
五折权重融合；不再接 Face X-Ray、不做篡改分类。基线：单 CLIP 帧分支。
两者都使用 identity 校准、只输出辅助线索。P3 只在 UADFV 域内评估。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from core.errors import DetectorError
from core.fusion import fuse_probability_matrix
from core.schema import Modality, Sample, SignalSet
from stages.p3.video_features import VideoFeatureExtractor
from stages.p3.video_inference import video_probabilities

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "p3" / "video_model.joblib"
POLICY_PATH = Path(__file__).resolve().parents[1] / "models" / "p3" / "fusion_policy.json"


class _VideoBase:
    """共用抽帧、特征提取与 P3 各子分支概率计算。"""

    modality = Modality.VIDEO

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.exists():
            raise DetectorError(f"找不到视频模型 {path}")
        try:
            self.bundle = joblib.load(path)
            self._inference_bundle = self.bundle
            self.extractor = VideoFeatureExtractor(
                target_fps=float(self.bundle.get("target_fps", 1.0)),
                max_frames=int(self.bundle.get("max_frames", 32)),
                allow_clip=True,
            )
        except Exception as exc:
            raise DetectorError(
                f"视频模型加载失败：{type(exc).__name__}: {exc}"
            ) from exc

    def _infer(self, sample: Sample) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            result = self.extractor.extract(sample.path, keep_previews=False)
        except Exception as exc:
            raise DetectorError(
                f"视频解码/特征提取失败：{sample.path.name}（{exc}）"
            ) from exc
        frames = result.get("frames")
        if frames is None or len(frames) == 0:
            raise DetectorError(f"视频未抽取到有效帧：{sample.path.name}")
        if result.get("clip_frames") is None:
            raise DetectorError(
                "视频主方案与基线都需要 CLIP 帧特征；当前缓存/依赖不可用。"
            )
        try:
            prediction = video_probabilities(result, self._inference_bundle)
        except Exception as exc:
            raise DetectorError(
                f"视频模型推理失败：{sample.path.name}（{type(exc).__name__}: {exc}）"
            ) from exc
        return result, prediction

    def _common_warnings(self, sample: Sample, result: dict[str, Any]) -> list[str]:
        meta = result["meta"]
        # 输入适配层在抽出帧之前写入的旧占位提示已过时；原地去除，避免
        # pipeline 再把这条旧 warning 合并回最终报告。
        sample.quality.warnings[:] = [
            warning for warning in sample.quality.warnings
            if "P0 未解析视频" not in warning
        ]
        warnings = list(sample.quality.warnings)
        if meta["n_frames"] < 8:
            warnings.append(
                f"仅抽到 {meta['n_frames']} 帧，时序统计与最大值聚合不稳定"
            )
        warnings.append(
            "视频模型仅在 UADFV 域内评估；SDFVD 等域外仅保留弱排序、"
            "边界样本多，不是通用 AI 视频检测器。结果只作辅助线索，"
            "不代表可自动裁决。"
        )
        return warnings


def fuse_p3_scores(
    probabilities: dict[str, float],
    policy: dict[str, Any],
) -> tuple[float, list[str], list[float], float]:
    """按已保存的原 P3 融合规则计算主概率，并严格校验分支完整性。"""
    if policy.get("policy") != "fitted_logit":
        raise DetectorError(f"不支持的视频融合策略：{policy.get('policy')}")
    branches = list(policy.get("branches", []))
    weights = [float(value) for value in policy.get("weights", [])]
    if not branches or len(branches) != len(weights):
        raise DetectorError("视频融合策略的分支或权重不完整")
    missing = [name for name in branches if name not in probabilities]
    if missing:
        raise DetectorError(f"视频融合缺少必需分支：{missing}")
    matrix = np.asarray([[float(probabilities[name]) for name in branches]])
    fused = float(fuse_probability_matrix(
        matrix, weights, float(policy.get("intercept", 0.0))
    )[0])
    return fused, branches, weights, float(policy.get("intercept", 0.0))


class VideoPrimaryDetector(_VideoBase):
    """视频唯一对外主方案：P3 三路拟合 logit 融合；不接 Face X-Ray。"""

    name = "video.p3-fusion"
    version = "0.4.0-video-primary"

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        policy_path: str | Path = POLICY_PATH,
    ) -> None:
        super().__init__(model_path)
        path = Path(policy_path)
        if not path.exists():
            raise DetectorError(f"找不到视频融合策略 {path}")
        try:
            policy = json.loads(path.read_text(encoding="utf-8")).get("video", {})
        except Exception as exc:
            raise DetectorError(f"视频融合策略读取失败：{exc}") from exc
        # 在构造阶段检查一次，避免到推理中途才失败。
        fuse_p3_scores({name: 0.5 for name in policy.get("branches", [])}, policy)
        self.policy = policy
        # 只保留 P3 主方案和其内部信号所需的三张头；不计算落选的 combined 头。
        self._inference_bundle = {
            **self.bundle,
            "video_models": {
                name: self.bundle["video_models"][name]
                for name in ("frame_prob", "clip_prob", "stats")
            },
        }

    def predict(self, sample: Sample) -> SignalSet:
        result, prediction = self._infer(sample)
        probabilities = prediction["probabilities"]
        fused, branches, weights, intercept = fuse_p3_scores(probabilities, self.policy)
        frame_probs = np.asarray(prediction["frame_probabilities"], dtype=float)
        if frame_probs.size == 0:
            raise DetectorError(f"未得到有效逐帧分数：{sample.path.name}")
        meta = result["meta"]
        temporal = [float(value) for value in result["temporal"]]
        peak_index = int(np.argmax(frame_probs))
        peak_time = float(result["times_s"][peak_index])
        warnings = self._common_warnings(sample, result)
        clues = [
            "视频主方案（P3 三路拟合 logit）最终 P(伪造/AI)="
            f"{fused:.3f}；"
            + "，".join(f"{name}={float(probabilities[name]):.3f}" for name in branches),
            f"按 {meta['target_fps']:.0f} fps 抽取 {meta['n_frames']} 帧"
            f"（视频时长 {meta['duration_s']:.2f}s）；CLIP 帧分支用于逐帧证据",
            f"最高分帧位于 {peak_time:.1f}s，逐帧 P(伪造/AI)={frame_probs[peak_index]:.3f}",
            f"帧间差异均值={temporal[0]:.4f}，清晰度均值={temporal[2]:.1f}，"
            f"亮度均值={temporal[4]:.3f}",
            "主方案不接 Face X-Ray：不输出篡改类型，只作人工复核线索",
        ]
        return SignalSet(
            detector=self.name,
            detector_version=self.version,
            p_ai=fused,
            p_tamper=None,
            signals={
                "frame_prob": float(probabilities["frame_prob"]),
                "clip_prob": float(probabilities["clip_prob"]),
                "stats_prob": float(probabilities["stats"]),
                "fused_prob": fused,
            },
            evidence={
                "model": self.bundle.get("version"),
                "selected_method": "p3_fused_logit",
                "model_role": "video_primary",
                "training_domain": "UADFV 人脸换脸视频（仅视觉）",
                "fusion": {
                    "policy": "fitted_logit",
                    "branches": branches,
                    "weights": weights,
                    "intercept": intercept,
                },
                "n_frames": meta["n_frames"],
                "duration_s": meta["duration_s"],
                "target_fps": meta["target_fps"],
                "frame_times_s": [float(value) for value in result["times_s"]],
                "frame_probabilities": [float(value) for value in frame_probs],
                "temporal_features": temporal,
                "facexray": {"used": False, "reason": "主方案不启用 P5 专家"},
                "notes": "不输出篡改类、不加载旧校准器；无自研音轨/跨模态分支",
            },
            text_clues=clues,
            quality_warnings=warnings,
            notes=[
                "视频唯一主方案：P3 stats+clip_prob+frame_prob 拟合 logit 融合",
                "未接入 P5 Face X-Ray；无篡改输出；identity 校准",
                "仅 UADFV 域内评估，域外泛化未验证；所有输出仅转人工复核",
            ],
            quality_flags={"advisory_only": True, "video_domain_unverified": True},
        )


class VideoClipBaselineDetector(_VideoBase):
    """纯对照基线：只取 P3 的单 CLIP 帧分支概率，不作第二套对外方案。"""

    name = "video.clip-frame"
    version = "0.1.0-video-baseline"

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        super().__init__(model_path)
        # 单 CLIP 帧基线只需 clip_prob 头。
        self._inference_bundle = {
            **self.bundle,
            "video_models": {
                "clip_prob": self.bundle["video_models"]["clip_prob"],
            },
        }

    def predict(self, sample: Sample) -> SignalSet:
        result, prediction = self._infer(sample)
        clip_prob = float(prediction["probabilities"]["clip_prob"])
        frame_probs = np.asarray(prediction["frame_probabilities"], dtype=float)
        meta = result["meta"]
        warnings = self._common_warnings(sample, result)
        return SignalSet(
            detector=self.name,
            detector_version=self.version,
            p_ai=clip_prob,
            p_tamper=None,
            signals={"clip_prob": clip_prob},
            evidence={
                "model": self.bundle.get("version"),
                "selected_method": "clip_prob",
                "model_role": "video_baseline",
                "training_domain": "UADFV 人脸换脸视频（仅视觉）",
                "n_frames": meta["n_frames"],
                "duration_s": meta["duration_s"],
                "target_fps": meta["target_fps"],
                "frame_probabilities": [float(value) for value in frame_probs],
            },
            text_clues=[
                f"视频对照基线（单 CLIP 帧分支）P(伪造/AI)={clip_prob:.3f}",
                "不融合统计/取证分支，不加载旧校准器；只作内部对照",
            ],
            quality_warnings=warnings,
            notes=[
                "视频对照基线：仅 P3 的 clip_prob 分支",
                "不是第二套对外方案，不进入默认自动路由",
            ],
            quality_flags={"advisory_only": True, "video_domain_unverified": True},
        )
