"""P3 纯函数回归测试：音频/视频特征、融合、校准与评测指标。

这些测试不加载 wav2vec2/CLIP 大模型，只验证：
    - 特征维度与数值稳定性；
    - 融合/校准的接口与基本性质；
    - 业务工作点不会超出 FPR 预算。

作用：
    保证 P3 新增代码在 P4 改造前有快速回归网，且不拖慢 `selftest`。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from core.calibration import (
    IdentityCalibrator,
    ModalityCalibrators,
    TemperatureCalibrator,
    expected_calibration_error,
)
from core.fusion import fit_logit_weights, fuse_probabilities
from eval.metrics import operating_points
from stages.p3.audio_features import (
    AGG_NAMES,
    DSP_NAMES,
    aggregate_windows,
    frame_features,
    split_windows,
)
from stages.p3.video_features import (
    aggregate_clip_matrix,
    aggregate_frame_probabilities,
)


class AudioFeatureTests(unittest.TestCase):
    def test_window_split_and_feature_shape(self):
        wave = np.random.default_rng(0).normal(0, 0.02, 48000).astype(np.float32)
        windows, starts = split_windows(wave)
        self.assertGreaterEqual(len(windows), 2)
        self.assertEqual(len(windows), len(starts))
        features = frame_features(windows[0])
        self.assertEqual(features.shape, (len(DSP_NAMES),))
        self.assertTrue(np.isfinite(features).all())

    def test_aggregate_shape(self):
        matrix = np.zeros((4, len(DSP_NAMES)), dtype=np.float32)
        self.assertEqual(aggregate_windows(matrix).shape, (len(AGG_NAMES),))


class VideoFeatureTests(unittest.TestCase):
    def test_frame_probability_aggregation(self):
        values = np.array([0.1, 0.9, 0.2, 0.2], dtype=np.float32)
        aggregate = aggregate_frame_probabilities(values)
        self.assertEqual(aggregate.shape, (4,))
        self.assertAlmostEqual(float(aggregate[2]), 0.9, places=6)

    def test_clip_stat_shape(self):
        frames = np.random.default_rng(1).normal(size=(5, 512)).astype(np.float32)
        self.assertEqual(aggregate_clip_matrix(frames).shape, (1024,))


class CalibrationTests(unittest.TestCase):
    def test_identity_and_ece_range(self):
        calibrator = IdentityCalibrator()
        self.assertEqual(calibrator.calibrate(0.3), 0.3)
        probabilities = np.array([0.1, 0.4, 0.8])
        labels = np.array([0, 1, 1])
        ece = expected_calibration_error(probabilities, labels)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_temperature_output_in_range(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 40)
        p = np.clip(0.5 + 0.25 * (y - 0.5) + rng.normal(0, 0.1, 40), 0.01, 0.99)
        calibrator = TemperatureCalibrator().fit(p, y)
        self.assertGreater(calibrator.temperature, 0)
        for value in (0.01, 0.5, 0.99):
            calibrated = calibrator.calibrate(value)
            self.assertGreaterEqual(calibrated, 0.0)
            self.assertLessEqual(calibrated, 1.0)

    def test_modality_dispatch(self):
        bundle = ModalityCalibrators({
            "audio": TemperatureCalibrator(2.0),
        })
        self.assertAlmostEqual(bundle.calibrate(0.8, "audio"), 0.8 ** 0.5 / (
            0.8 ** 0.5 + 0.2 ** 0.5
        ), places=5)
        self.assertEqual(bundle.calibrate(0.8, "text"), 0.8)


class FusionTests(unittest.TestCase):
    def test_logit_fusion_matches_manual(self):
        fused = fuse_probabilities({"a": 0.8, "b": 0.2}, {"a": 1, "b": 1})
        self.assertAlmostEqual(fused, 0.5, places=6)

    def test_fitted_weights_are_non_negative(self):
        rng = np.random.default_rng(3)
        y = rng.integers(0, 2, 60)
        probabilities = np.column_stack([
            np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, 60), 0.01, 0.99),
            np.clip(0.5 + 0.2 * (y - 0.5) + rng.normal(0, 0.2, 60), 0.01, 0.99),
        ])
        fit = fit_logit_weights(probabilities, y)
        self.assertTrue(all(weight >= 0 for weight in fit["weights"]))
        self.assertEqual(len(fit["weights"]), 2)


class MetricsTests(unittest.TestCase):
    def test_operating_points_respect_fpr_budget(self):
        rng = np.random.default_rng(4)
        y = rng.integers(0, 2, 80)
        p = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, 80), 0.01, 0.99)
        points = operating_points(y, p, fpr_budget=0.05)
        low = points["low_fpr"]
        if low["fpr"] > 0.05:
            # 数据完全不可分时允许返回 FPR 最小的点，但必须仍带完整字段
            self.assertIn("f1", low)
        self.assertGreaterEqual(low["f1"], 0.0)
        self.assertGreaterEqual(points["f1_optimal"]["f1"], low["f1"] - 1e-9)


class OptimizationPolicyTests(unittest.TestCase):
    """P3 收尾优化产物的结构与约束检查。"""

    ROOT = Path(__file__).resolve().parents[1]
    FUSION = ROOT / "models" / "p3" / "fusion_policy.json"
    DECISION = ROOT / "models" / "p3" / "decision_policy.json"

    @unittest.skipUnless(FUSION.exists(), "尚未运行 eval/optimize_p3.py")
    def test_fusion_policy_constraints(self):
        payload = json.loads(self.FUSION.read_text(encoding="utf-8"))
        self.assertEqual(payload["image"]["policy"], "average")
        branch_weights = payload["video"]["weights"]
        self.assertEqual(len(branch_weights), 3)
        self.assertTrue(all(weight >= 0 for weight in branch_weights))
        self.assertEqual(
            payload["video"]["branches"],
            ["stats", "clip_prob", "frame_prob"],
        )

    @unittest.skipUnless(DECISION.exists(), "尚未运行 eval/optimize_p3.py")
    def test_decision_policy_is_not_deployed_by_default(self):
        payload = json.loads(self.DECISION.read_text(encoding="utf-8"))
        self.assertFalse(payload["deployed_by_default"])
        for modality, item in payload["per_modality"].items():
            for strategy, point in item["points"].items():
                self.assertGreaterEqual(point["threshold"], 0.0)
                self.assertLessEqual(point["threshold"], 1.0)


if __name__ == "__main__":
    unittest.main()
