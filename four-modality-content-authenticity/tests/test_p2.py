"""P2 特征与指标单元测试。

只测试纯函数，不加载 GPT-2/CLIP 权重，不依赖网络或大数据集。
覆盖：
    - 文本风格特征维度与换行归一化；
    - 图像 256 标准化、取证特征维度与 ELA/FFT 图；
    - 分辨率/格式基线特征；
    - 二分类指标（FPR/FNR/AUC）。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stages.p2.common import binary_metrics
from stages.p2.image_features import (
    FORENSIC_NAMES,
    forensic_features,
    format_features,
    resolution_features,
    standardize_image,
)
from stages.p2.text_features import STYLE_NAMES, style_features


class TextFeatureTests(unittest.TestCase):
    def test_style_shape_and_names(self) -> None:
        features = style_features("This is a short test. It has two sentences!")
        self.assertEqual(features.shape, (len(STYLE_NAMES),))
        self.assertTrue(np.all(np.isfinite(features)))

    def test_newline_normalization(self) -> None:
        lf = "First sentence.\nSecond sentence.\nThird."
        crlf = "First sentence.\r\nSecond sentence.\r\nThird."
        np.testing.assert_allclose(style_features(lf), style_features(crlf), rtol=1e-6)


class ImageFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        image = Image.new("RGB", (80, 60), (0, 0, 0))
        pixels = image.load()
        for y in range(60):
            for x in range(80):
                pixels[x, y] = (x * 3 % 256, y * 4 % 256, 128)
        self.image = image
        self.path = self.tmp / "sample.png"
        image.save(self.path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_standardize_image(self) -> None:
        standardized = standardize_image(self.image)
        self.assertEqual(standardized.size, (256, 256))
        self.assertEqual(standardized.mode, "RGB")
        # 返回的是已解码的像素副本；标准化过程内部已完成 JPEG Q90 重编码
        self.assertTrue(np.asarray(standardized).shape == (256, 256, 3))

    def test_forensic_features_shape_and_maps(self) -> None:
        features, maps = forensic_features(self.image)
        self.assertEqual(features.shape, (len(FORENSIC_NAMES),))
        self.assertTrue(np.all(np.isfinite(features)))
        self.assertEqual(maps["ela"].shape, (60, 80))
        self.assertEqual(maps["fft"].shape, (256, 256))
        self.assertGreater(len(maps["radial"]), 10)

    def test_baseline_features(self) -> None:
        resolution = resolution_features(self.image)
        self.assertEqual(resolution.shape, (4,))
        self.assertEqual(resolution[0], 80)
        self.assertEqual(resolution[1], 60)
        fmt = format_features(self.path)
        self.assertEqual(fmt.tolist(), [1.0, 0.0, 0.0])


class MetricsTests(unittest.TestCase):
    def test_binary_metrics(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 0])
        y_prob = np.array([0.1, 0.6, 0.9, 0.2])
        result = binary_metrics(y_true, y_pred, y_prob)
        self.assertAlmostEqual(result["fpr"], 0.5)
        self.assertAlmostEqual(result["fnr"], 0.5)
        self.assertAlmostEqual(result["auc"], 0.75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
