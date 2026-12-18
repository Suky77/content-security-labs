"""信号融合模块。

功能：
    把一个检测器的多个子信号（如神经网络分数、取证分数）合成一个总分数。
    本模块不做跨模态联合检测；当前系统一次只处理一个文件、一个模态。

原理（为什么在 logit 空间做加权平均）：
    概率 0.99 和 0.98 在数值上只差 0.01，但在"证据强度"上差异巨大；
    直接对概率做算术平均会低估强证据。先转 logit（对数几率）再加权平均，
    等价于对"几率"做几何平均，能更合理地处理接近 0/1 的分数。
    通用 fuse_probabilities：z = Σ w_i · logit(p_i) / Σ w_i；
    带截距的 fuse_probability_matrix：z = Σ w_i · logit(p_i) + b。

P0 与 P3 的区别：
    P0：Dummy 仅在内部用固定权重生成 p_ai，用于验证链路；
    P3：视频在验证折上拟合 logit 权重；系统层直接使用检测器 p_ai。
"""

from __future__ import annotations

import math
from collections.abc import Mapping

_EPS = 1e-6


def clamp01(value: float) -> float:
    """把值截断到 [0, 1]，用于容错与数值稳定。"""
    return min(1.0, max(0.0, float(value)))


def logit(probability: float) -> float:
    """概率 → 对数几率；先截断到 (eps, 1-eps) 防止 log(0) 溢出。"""
    p = min(max(clamp01(probability), _EPS), 1.0 - _EPS)
    return math.log(p / (1.0 - p))


def sigmoid(value: float) -> float:
    """对数几率 → 概率；分正负实现，避免 exp 溢出。"""
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def fuse_probabilities(
    probabilities: Mapping[str, float],
    weights: Mapping[str, float] | None = None,
) -> float:
    """按权重在 logit 空间融合多个概率。

    Args:
        probabilities: 子信号名 → 概率分数。
        weights: 子信号名 → 非负权重；缺失的键按 0 处理；
                 若为空或总权重为 0，则退化为等权平均。

    Returns:
        融合后的概率，位于 [0, 1]。
    """
    if not probabilities:
        raise ValueError("至少需要一个待融合的概率")

    items = [(name, clamp01(value)) for name, value in probabilities.items()]
    if weights is None:
        effective = {name: 1.0 for name, _ in items}
    else:
        effective = {name: max(0.0, float(weights.get(name, 0.0))) for name, _ in items}

    total_weight = sum(effective.values())
    if total_weight <= 0:
        # 没有任何有效权重时，等权平均是最保守、可解释的退路
        effective = {name: 1.0 for name, _ in items}
        total_weight = float(len(effective))

    weighted_logit = sum(effective[name] * logit(value) for name, value in items)
    return sigmoid(weighted_logit / total_weight)


def fit_logit_weights(
    probabilities,
    labels,
    l2: float = 1e-3,
) -> dict:
    """在验证折上拟合非负 logit 融合权重。

    目标：``p = sigmoid(Σ w_i·logit(p_i) + b)``，其中 ``w_i ≥ 0``。
    非负约束保证每个子信号只能是“支持伪造的证据”，不会出现
    “某个信号越高反而越像真实”这种难以解释的权重。

    Args:
        probabilities: 形状 [N, K] 的子信号概率矩阵。
        labels: 0/1 标签，1 表示伪造/AI。
        l2: 权重平方惩罚，抑制 50–100 条样本上的过拟合。

    Returns:
        {"weights": [w1..wK], "intercept": b}
    """
    import numpy as np
    from scipy.optimize import minimize

    P = np.asarray(probabilities, dtype=np.float64)
    if P.ndim == 1:
        P = P.reshape(-1, 1)
    y = np.asarray(labels, dtype=np.float64)
    Z = np.vectorize(logit)(P)
    k = P.shape[1]

    def negative_log_likelihood(params) -> float:
        weights = params[:k]
        intercept = params[k]
        z = Z @ weights + intercept
        p = np.array([sigmoid(value) for value in z])
        p = np.clip(p, 1e-6, 1 - 1e-6)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return float(nll + l2 * float(np.sum(weights ** 2)))

    initial = np.full(k + 1, 1.0 / max(k, 1))
    initial[-1] = 0.0
    result = minimize(
        negative_log_likelihood,
        initial,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * k + [(None, None)],
    )
    return {
        "weights": [float(value) for value in result.x[:k]],
        "intercept": float(result.x[k]),
        "success": bool(result.success),
    }


def fuse_probability_matrix(probabilities, weights, intercept: float = 0.0):
    """用拟合好的权重融合概率矩阵，返回 [N] 概率数组。"""
    import numpy as np

    P = np.asarray(probabilities, dtype=np.float64)
    if P.ndim == 1:
        P = P.reshape(-1, 1)
    Z = np.vectorize(logit)(P)
    z = Z @ np.asarray(weights, dtype=np.float64) + float(intercept)
    return np.array([sigmoid(value) for value in z], dtype=np.float64)
