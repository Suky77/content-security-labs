"""图像线轻量回归：基线可独立运行、分数可复算、只给人工复核建议。

常规自检不加载 CLIP/GPT-2；图像主方案另做一次真实冒烟。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
from PIL import Image

from core.errors import UnsupportedModalityError
from core.pipeline import AnalysisPipeline
from core.schema import Modality, RecommendedAction
from detectors import build_default_registry
from detectors.image_forensic import ImageForensicDetector
from detectors.image_primary import ImagePrimaryDetector
from stages.p2.image_features import forensic_features, standardize_image

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "data" / "demo" / "image_ai.png"


class ImageBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.pipeline = AnalysisPipeline(
            build_default_registry("image_baseline"),
            artifacts_root=self.tmp / "artifacts",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_baseline_is_single_modality_forensic(self) -> None:
        registry = build_default_registry("image_baseline")
        self.assertIsInstance(registry.get(Modality.IMAGE), ImageForensicDetector)
        with self.assertRaises(UnsupportedModalityError):
            registry.get(Modality.TEXT)

    def test_probability_matches_existing_head_and_artifacts_exist(self) -> None:
        report = self.pipeline.analyze(IMAGE)
        bundle = joblib.load(ROOT / "models" / "p2" / "image_model.joblib")
        model = bundle["models"]["forensic_std"]
        with Image.open(IMAGE) as source:
            rgb = source.convert("RGB").copy()
        standardized = standardize_image(
            rgb,
            size=int(bundle.get("standard_size", 256)),
            quality=int(bundle.get("jpeg_quality", 90)),
        )
        features, _ = forensic_features(standardized)
        scaled = model["scaler"].transform(features.reshape(1, -1))
        expected = float(model["clf"].predict_proba(scaled)[0, 1])

        self.assertEqual(report.detector, "image.forensic-lr")
        self.assertEqual(set(report.evidence["signals"]), {"forensic_prob"})
        self.assertAlmostEqual(
            report.evidence["signals"]["forensic_prob"], expected, places=10
        )
        self.assertEqual(report.evidence["calibrator"], "identity-v0")
        self.assertIs(report.recommended_action, RecommendedAction.MANUAL_REVIEW)
        self.assertTrue(report.evidence["quality_flags"]["advisory_only"])
        self.assertTrue(report.evidence["quality_flags"]["image_domain_unverified"])
        self.assertTrue(any("GLIDE" in item for item in report.quality.warnings))
        out_dir = self.tmp / "artifacts" / report.sid
        for name in ("signals.json", "evidence.txt", "report.json"):
            self.assertTrue((out_dir / name).is_file(), name)

    def test_primary_contract_does_not_advertise_legacy_hybrid(self) -> None:
        self.assertEqual(ImagePrimaryDetector.name, "image.forensics-clip")
        self.assertEqual(ImagePrimaryDetector.modality, Modality.IMAGE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
