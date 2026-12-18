"""概率校准模块。

功能：
    - ``IdentityCalibrator``：恒等映射（P0 保留，保证无模型时链路可跑）；
    - ``TemperatureCalibrator``：温度缩放，在验证折上学习一个温度 T；
    - ``IsotonicCalibrator``：等渗回归，学习单调分段映射；
    - ``ModalityCalibrators``：按模态分发校准器（文本/图像/音频/视频各自一张曲线）；
    - ``expected_calibration_error``：ECE 指标；
    - ``fit_cross_fitted``：跨折拟合，避免用同一批数据既拟合又评估校准器。

原理（为什么需要校准）：
    神经网络 softmax 或手工分数常常过度自信：输出 0.9 不代表 90% 的样本
    真的属于该类。校准在验证集上学习一个单调映射，使
    “预测概率 ≈ 实际正确率”，从而让四层输出中的“置信度”真正反映把握，
    并支持 ECE/可靠性图评估。

    - 温度缩放：p' = sigmoid(logit(p) / T)，只学一个参数 T。
      T > 1 把过自信的概率往 0.5 压，T < 1 则更尖锐；样本少时最稳。
    - 等渗回归：在概率轴上拟合单调阶梯函数，表达力更强，但小样本易过拟合。
    - 跨折校准：对第 k 折用其余折的概率拟合校准器，再应用到第 k 折，
      避免“用测试折自身拟合校准器”的乐观偏差。

作用：
    让报告里的 confidence 可解释、可验证；P3 的融合方案对比与
    P4 的对抗实验都需要一个可信的概率尺度。
"""

from __future__ import annotations

import math
from typing import Any, Protocol

from core.fusion import logit, sigmoid


class Calibrator(Protocol):
    """校准器接口：接受原始概率，返回校准后概率。"""

    name: str

    def calibrate(
        self,
        probability: float,
        modality: str | None = None,
    ) -> float:
        ...


class IdentityCalibrator:
    """恒等校准器（无模型时的安全默认值）。"""

    name: str = "identity-v0"
    description: str = "恒等映射：置信度未校准，不能按字面解释为准确率"

    def calibrate(
        self,
        probability: float,
        modality: str | None = None,
    ) -> float:
        """原样返回，但做一次范围校验，提前暴露上游 bug。"""
        value = float(probability)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"待校准概率必须位于 [0, 1]，实际为 {probability}")
        return value


class TemperatureCalibrator:
    """温度缩放校准器。

    ``temperature`` 在 ``fit`` 中通过最小化负对数似然学得；
    只有 50–100 条样本时，单参数模型比等渗回归更不容易过拟合。
    """

    name: str = "temperature-v1"

    def __init__(self, temperature: float = 1.0) -> None:
        if temperature <= 0:
            raise ValueError("温度必须为正数")
        self.temperature = float(temperature)
        self.fit_nll: float | None = None

    def fit(
        self,
        probabilities: Any | list[float],
        labels: Any | list[int],
    ) -> "TemperatureCalibrator":
        """在给定概率与 0/1 标签上学习温度。"""
        import numpy as np
        from scipy.optimize import minimize_scalar

        p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1 - 1e-6)
        y = np.asarray(labels, dtype=np.float64)
        logits = np.array([logit(value) for value in p])

        def negative_log_likelihood(log_temperature: float) -> float:
            scale = math.exp(float(log_temperature))
            calibrated = np.array([sigmoid(value / scale) for value in logits])
            calibrated = np.clip(calibrated, 1e-6, 1 - 1e-6)
            return float(
                -np.mean(
                    y * np.log(calibrated) + (1 - y) * np.log(1 - calibrated)
                )
            )

        # 温度范围限制在 e^-3 .. e^3（约 0.05–20），防止极端值
        result = minimize_scalar(
            negative_log_likelihood, bounds=(-3.0, 3.0), method="bounded"
        )
        self.temperature = float(math.exp(float(result.x)))
        self.fit_nll = float(result.fun)
        return self

    def calibrate(
        self,
        probability: float,
        modality: str | None = None,
    ) -> float:
        return sigmoid(logit(float(probability)) / self.temperature)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "temperature", "temperature": self.temperature}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TemperatureCalibrator":
        return cls(temperature=float(payload.get("temperature", 1.0)))


class IsotonicCalibrator:
    """等渗回归校准器（表达力更强，小样本需谨慎解读）。"""

    name: str = "isotonic-v1"

    def __init__(self) -> None:
        self.model = None

    def fit(
        self,
        probabilities: Any | list[float],
        labels: Any | list[int],
    ) -> "IsotonicCalibrator":
        import numpy as np
        from sklearn.isotonic import IsotonicRegression

        self.model = IsotonicRegression(
            out_of_bounds="clip", y_min=0.0, y_max=1.0
        ).fit(
            np.asarray(probabilities, dtype=np.float64),
            np.asarray(labels, dtype=np.float64),
        )
        return self

    def calibrate(
        self,
        probability: float,
        modality: str | None = None,
    ) -> float:
        if self.model is None:
            return float(probability)
        return float(self.model.predict([float(probability)])[0])


class ModalityCalibrators:
    """按模态分发的校准器集合。

    文本、图像、音频、视频的分数分布不同，用同一条校准曲线会互相干扰；
    流水线根据样本模态选择对应校准器，没有配置的模态回退到恒等映射。
    """

    name: str = "per-modality-v1"

    def __init__(
        self,
        calibrators: dict[str, Any] | None = None,
    ) -> None:
        self.calibrators = dict(calibrators or {})
        self.default = IdentityCalibrator()

    def calibrate(
        self,
        probability: float,
        modality: str | None = None,
    ) -> float:
        calibrator = self.calibrators.get(str(modality), self.default)
        return calibrator.calibrate(probability)

    def describe(self) -> dict[str, str]:
        return {
            modality: getattr(calibrator, "name", type(calibrator).__name__)
            for modality, calibrator in sorted(self.calibrators.items())
        }


def expected_calibration_error(
    probabilities: Any | list[float],
    labels: Any | list[int],
    bins: int = 10,
) -> float:
    """等宽分箱的期望校准误差 ECE。

    ECE = Σ (n_b / N) · |平均置信度_b − 实际准确率_b|；
    0 表示完美校准，数值越小越好。样本少时 ECE 波动大，
    报告中应与可靠性图、bootstrap 区间一起看。
    """
    import numpy as np

    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        if not mask.any():
            continue
        confidence = float(p[mask].mean())
        accuracy = float(y[mask].mean())
        total += float(mask.mean()) * abs(confidence - accuracy)
    return float(total)


def fit_cross_fitted(
    probabilities: Any | list[float],
    labels: Any | list[int],
    folds: Any | list[int],
    kind: str = "temperature",
) -> dict[str, Any]:
    """跨折拟合校准器。

    Returns:
        {
          "calibrated": 校准后的概率数组（与输入同序）,
          "final": 在全量数据上拟合的校准器（供部署）,
          "per_fold": [{"fold", "temperature" or None, "n_train", "n_test"}],
        }
    """
    import numpy as np

    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    fold_values = np.asarray(folds, dtype=np.int64)
    calibrated = np.zeros_like(p)

    def build() -> Any:
        return (
            IsotonicCalibrator()
            if kind == "isotonic"
            else TemperatureCalibrator()
        )

    details: list[dict[str, Any]] = []
    for fold in sorted(set(int(value) for value in fold_values)):
        train = fold_values != fold
        test = fold_values == fold
        calibrator = build().fit(p[train], y[train])
        calibrated[test] = np.array(
            [calibrator.calibrate(value) for value in p[test]]
        )
        details.append({
            "fold": fold,
            "n_train": int(train.sum()),
            "n_test": int(test.sum()),
            "temperature": getattr(calibrator, "temperature", None),
        })

    final = build().fit(p, y)
    return {"calibrated": calibrated, "final": final, "per_fold": details}
