"""最终交付回归：自动路由、懒加载、单模态主/基线保留策略。"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cli import build_pipeline
from core.calibration import ModalityCalibrators, TemperatureCalibrator
from core.pipeline import AnalysisPipeline
from core.registry import DetectorRegistry
from core.schema import Modality, SignalSet
from detectors import build_default_registry, build_dummy_registry


class FinalAutoRouteTests(unittest.TestCase):
    def test_auto_registry_registers_four_modalities_lazily(self) -> None:
        env = dict(os.environ)
        env.pop("MMDET_DETECTOR_MODE", None)
        previous = os.environ.pop("MMDET_DETECTOR_MODE", None)
        try:
            registry = build_default_registry()
            self.assertEqual(
                [m.value for m in registry.modalities()],
                ["audio", "image", "text", "video"],
            )
            self.assertEqual(registry._detectors, {})
        finally:
            if previous is not None:
                os.environ["MMDET_DETECTOR_MODE"] = previous

    def test_auto_factory_loads_only_requested_detector_once(self) -> None:
        class FakeText:
            modality = Modality.TEXT
            name = "fake.text"
            version = "0"

            def predict(self, sample):
                return SignalSet(
                    detector=self.name, detector_version=self.version, p_ai=0.1
                )

        with patch("detectors._load_class", return_value=FakeText) as loader:
            registry = build_default_registry("auto")
            self.assertEqual(loader.call_count, 0)
            first = registry.get(Modality.TEXT)
            second = registry.get(Modality.TEXT)
            self.assertIs(first, second)
            self.assertEqual(loader.call_count, 1)

    def test_auto_pipeline_calibrates_text_only(self) -> None:
        previous = os.environ.pop("MMDET_DETECTOR_MODE", None)
        try:
            pipeline = build_pipeline()
            self.assertEqual(
                [m.value for m in pipeline.registry.modalities()],
                ["audio", "image", "text", "video"],
            )
            text_score = pipeline.calibrator.calibrate(0.8, modality="text")
            image_score = pipeline.calibrator.calibrate(0.8, modality="image")
            self.assertNotAlmostEqual(text_score, 0.8, places=6)
            self.assertAlmostEqual(image_score, 0.8, places=12)
        finally:
            if previous is not None:
                os.environ["MMDET_DETECTOR_MODE"] = previous

    def test_removed_legacy_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "未知的检测器模式"):
            build_default_registry("legacy")

    def test_report_names_effective_calibrator_not_only_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = AnalysisPipeline(
                build_dummy_registry(),
                artifacts_root=Path(tmp) / "artifacts",
                calibrator=ModalityCalibrators(
                    {"text": TemperatureCalibrator(2.0)}
                ),
            )
            text_report = pipeline.analyze(ROOT / "data" / "demo" / "text_real.txt")
            image_report = pipeline.analyze(ROOT / "data" / "demo" / "image_ai.png")
            self.assertEqual(text_report.evidence["calibrator"], "temperature-v1")
            self.assertEqual(image_report.evidence["calibrator"], "identity-v0")

    def test_auto_build_does_not_import_heavy_backbones(self) -> None:
        code = (
            "import sys; from detectors import build_default_registry; "
            "r=build_default_registry(); "
            "print(sorted(m.value for m in r.modalities()), "
            "'torch' in sys.modules, 'transformers' in sys.modules)"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            completed.stdout.strip(),
            "['audio', 'image', 'text', 'video'] False False",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
