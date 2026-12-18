"""P3 音频推理：分支概率与窗口级参考分数。

功能：
    - ``branch_probabilities``：DSP / wav2vec2 / 混合三个分支各自的 P(AI)；
    - ``audio_probabilities``：按训练阶段选出的方法给出主概率；
    - ``window_scores``：为证据生成逐窗口参考分数曲线。

原理：
    分类头在训练时拟合于“文件级聚合特征”（均值+标准差）。窗口级分数
    如果直接用单窗特征，会与训练分布不一致；因此这里对每个窗口取
    **局部上下文窗口**（默认前后各 2 个窗）做同样的均值/标准差聚合，
    wav2vec2 分支取上下文窗口嵌入的均值，再套用同一分类头。
    该分数仅用于展示“哪个时间段更可疑”，不改变最终判定。

作用：
    让检测器的副信号、证据曲线与部署模型共享同一套特征与权重，
    避免“证据图好看但与判定无关”。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from stages.p3.audio_features import aggregate_windows


def _positive_probability(model: dict[str, Any], vector: np.ndarray) -> float:
    """用保存好的 {scaler, clf} 计算 P(fake/AI)。"""
    X = np.atleast_2d(np.asarray(vector, dtype=np.float32))
    X = model["scaler"].transform(X)
    return float(model["clf"].predict_proba(X)[0, 1])


def _branch_vector(result: dict[str, Any], method: str) -> np.ndarray | None:
    """按方法名拼出对应分支的特征向量；缺特征时返回 None。"""
    if method == "dsp":
        return result["dsp"]
    if method == "wav2vec":
        return result["wav2vec"]
    if method == "combined":
        if result.get("wav2vec") is None:
            return None
        return np.hstack([result["dsp"], result["wav2vec"]])
    return None


def branch_probabilities(
    result: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, float]:
    """计算 bundle 中所有可用分支的概率。"""
    probabilities: dict[str, float] = {}
    for method, model in bundle.get("models", {}).items():
        vector = _branch_vector(result, method)
        if vector is not None:
            probabilities[method] = _positive_probability(model, vector)
    return probabilities


def audio_probabilities(
    result: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """给出主概率与各分支概率。

    若部署环境缺少 wav2vec2（例如离线降级），而模型选择的是依赖它的方法，
    则自动回退到当前可用的最佳分支，并在返回值中标记回退原因。
    """
    probabilities = branch_probabilities(result, bundle)
    if not probabilities:
        raise RuntimeError("没有任何可用的音频分支（DSP 与 wav2vec2 都缺失）")

    selected = bundle.get("selected_method", "dsp")
    fallback = None
    if selected not in probabilities:
        fallback = (
            f"训练选择的方法是 {selected}，但运行时缺少其所需特征，"
            f"已回退到 {sorted(probabilities)[0]}"
        )
        selected = sorted(probabilities)[0]

    return {
        "p_ai": probabilities[selected],
        "probabilities": probabilities,
        "selected_method": selected,
        "fallback_note": fallback,
    }


def _context_features(
    result: dict[str, Any],
    start: int,
    stop: int,
) -> dict[str, np.ndarray | None]:
    """取一段窗口上下文的文件级等价特征。"""
    dsp_context = aggregate_windows(result["dsp_windows"][start:stop])
    wav_windows = result.get("wav2vec_windows")
    wav_context = (
        wav_windows[start:stop].mean(axis=0).astype(np.float32)
        if wav_windows is not None
        else None
    )
    combined = (
        np.hstack([dsp_context, wav_context])
        if wav_context is not None
        else None
    )
    return {"dsp": dsp_context, "wav2vec": wav_context, "combined": combined}


def window_scores(
    result: dict[str, Any],
    bundle: dict[str, Any],
    context: int = 2,
) -> list[dict[str, float]]:
    """生成逐窗口参考分数（用于证据时间线）。

    Args:
        context: 每个窗口左右各取多少个相邻窗口；默认 2（约 6 s 上下文）。

    Returns:
        [{"start_s": 0.0, "p_ai": 0.12}, ...]
    """
    per_window = result["dsp_windows"]
    count = len(per_window)
    model_name = bundle.get("selected_method", "dsp")
    if model_name not in bundle.get("models", {}):
        model_name = sorted(bundle.get("models", {}))[0]

    scores: list[dict[str, float]] = []
    for index in range(count):
        low = max(0, index - context)
        high = min(count, index + context + 1)
        features = _context_features(result, low, high)
        vector = features.get(model_name)
        if vector is None:
            # 例如缺少 wav2vec2 时，退回 DSP 分支保证曲线仍可生成
            vector = features["dsp"]
            used = "dsp"
        else:
            used = model_name
        scores.append({
            "index": index,
            "start_s": float(result["meta"]["starts_s"][index]),
            "p_ai": _positive_probability(bundle["models"][used], vector),
        })
    return scores
