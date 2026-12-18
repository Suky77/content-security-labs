"""P3 视频推理：帧级概率、PCA 统计与视频级主概率。

功能：
    - ``frame_probabilities``：按指定分支（forensic / clip）给出逐帧 P(AI)；
    - ``video_probabilities``：构造 frame_prob / clip_prob / stats / combined
      四种方法的向量，按训练阶段选出的方法给出主概率；
    - 返回证据所需的帧级概率（默认用 CLIP 分支，缺失时回退取证分支）。

原理：
    帧级模型与视频级模型分离：
        1. 帧级：单帧取证 18 维或 CLIP 512 维 → 逻辑回归；
        2. 聚合：帧概率取 mean/median/max/std；
        3. 文件级统计：取证统计 96 维与 CLIP 统计 1024 维各自 PCA 到 10 维，
           避免 50–100 条样本上的高维过拟合。
    运行时的任何缺失分支都会触发可解释的回退，而不是静默给出错误分数。

作用：
    让检测器、评测与证据模块共享同一推理路径，保证数字与图一致。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from stages.p3.video_features import (
    aggregate_clip_matrix,
    aggregate_frame_probabilities,
)


def _branch_frames(
    result: dict[str, Any],
    branch: str,
) -> np.ndarray | None:
    if branch == "clip":
        return result.get("clip_frames")
    return result.get("frames")


def frame_probabilities(
    result: dict[str, Any],
    bundle: dict[str, Any],
    branch: str | None = None,
) -> np.ndarray:
    """逐帧 P(伪造/AI)。"""
    branch = branch or bundle.get("evidence_frame_branch", "forensic")
    frames = _branch_frames(result, branch)
    model = bundle.get("frame_models", {}).get(branch)
    if frames is None or model is None:
        branch = "forensic"
        frames = _branch_frames(result, branch)
        model = bundle["frame_models"]["forensic"]
    scaled = model["scaler"].transform(np.atleast_2d(frames))
    return model["clf"].predict_proba(scaled)[:, 1].astype(np.float32)


def _aggregate_branch(
    result: dict[str, Any],
    bundle: dict[str, Any],
    branch: str,
) -> np.ndarray | None:
    model = bundle.get("frame_models", {}).get(branch)
    frames = _branch_frames(result, branch)
    if model is None or frames is None:
        return None
    scaled = model["scaler"].transform(np.atleast_2d(frames))
    probabilities = model["clf"].predict_proba(scaled)[:, 1]
    return aggregate_frame_probabilities(probabilities)


def video_probabilities(
    result: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """计算各视频方法的概率，并按选型返回主概率。"""
    forensic_aggregate = _aggregate_branch(result, bundle, "forensic")
    clip_aggregate = _aggregate_branch(result, bundle, "clip")

    stat_forensic = bundle["pca_forensic"].transform(
        np.atleast_2d(result["stat"])
    )
    stats = stat_forensic
    if clip_aggregate is not None and "pca_clip" in bundle:
        if result.get("clip_frames") is None:
            clip_aggregate = None
        else:
            stat_clip = bundle["pca_clip"].transform(
                np.atleast_2d(aggregate_clip_matrix(result["clip_frames"]))
            )
            stats = np.hstack([stat_forensic, stat_clip])

    # PCA 输出是 2D，帧概率聚合是 1D；统一成 2D 后再拼接
    forensic_vector = np.atleast_2d(forensic_aggregate)
    clip_vector = (
        np.atleast_2d(clip_aggregate) if clip_aggregate is not None else None
    )
    vectors: dict[str, np.ndarray | None] = {
        "frame_prob": forensic_vector,
        "clip_prob": clip_vector,
        "stats": stats,
        "combined": (
            np.hstack([stats, forensic_vector, clip_vector])
            if clip_vector is not None
            else None
        ),
    }

    probabilities: dict[str, float] = {}
    for method, model in bundle.get("video_models", {}).items():
        vector = vectors.get(method)
        if vector is None:
            continue
        scaled = model["scaler"].transform(np.atleast_2d(vector))
        probabilities[method] = float(model["clf"].predict_proba(scaled)[0, 1])

    selected = bundle.get("selected_method", "frame_prob")
    fallback = None
    if selected not in probabilities:
        fallback = (
            f"训练选择的方法 {selected} 在当前输入上不可用，"
            f"已回退到 {sorted(probabilities)[0]}"
        )
        selected = sorted(probabilities)[0]

    evidence_branch = bundle.get("evidence_frame_branch", "forensic")
    if evidence_branch == "clip" and result.get("clip_frames") is None:
        evidence_branch = "forensic"
    evidence_probs = frame_probabilities(result, bundle, evidence_branch)

    return {
        "p_ai": probabilities[selected],
        "probabilities": probabilities,
        "selected_method": selected,
        "fallback_note": fallback,
        "frame_probabilities": evidence_probs,
        "evidence_branch": evidence_branch,
        "frame_aggregates": {
            "forensic": forensic_aggregate,
            "clip": clip_aggregate,
        },
    }
