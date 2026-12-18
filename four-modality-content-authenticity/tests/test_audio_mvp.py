"""音频线轻量回归：DSP 基线可运行、注册隔离、重模型导入不自动加载。"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import UnsupportedModalityError
from core.pipeline import AnalysisPipeline
from core.schema import Modality, RecommendedAction
from detectors import build_default_registry
from detectors.audio_primary import AudioDSPBaselineDetector, AudioPrimaryDetector

AUDIO = ROOT / "data" / "demo" / "audio_real.wav"


class AudioBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_baseline_is_single_modality_audio(self) -> None:
        registry = build_default_registry("audio_baseline")
        self.assertIsInstance(
            registry.get(Modality.AUDIO), AudioDSPBaselineDetector
        )
        with self.assertRaises(UnsupportedModalityError):
            registry.get(Modality.VIDEO)
        self.assertEqual(registry.modalities(), [Modality.AUDIO])

    def test_dsp_baseline_real_smoke_and_safety_flags(self) -> None:
        pipeline = AnalysisPipeline(
            build_default_registry("audio_baseline"),
            artifacts_root=self.tmp / "artifacts",
        )
        report = pipeline.analyze(AUDIO)
        self.assertEqual(report.detector, "audio.dsp-lr")
        self.assertEqual(set(report.evidence["signals"]), {"dsp_prob"})
        score = report.evidence["signals"]["dsp_prob"]
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        self.assertEqual(report.evidence["calibrator"], "identity-v0")
        self.assertIs(report.recommended_action, RecommendedAction.MANUAL_REVIEW)
        self.assertTrue(report.evidence["quality_flags"]["advisory_only"])
        self.assertTrue(report.evidence["quality_flags"]["audio_domain_unverified"])
        out_dir = self.tmp / "artifacts" / report.sid
        for name in ("signals.json", "evidence.txt", "report.json"):
            self.assertTrue((out_dir / name).is_file(), name)

    def test_audio_module_import_does_not_load_torch_eagerly(self) -> None:
        self.assertEqual(AudioPrimaryDetector.name, "audio.wav2vec-linear")
        code = (
            "import sys; import detectors.audio_primary; "
            "print('torch' in sys.modules, 'transformers' in sys.modules)"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "False False")


if __name__ == "__main__":
    unittest.main(verbosity=2)
