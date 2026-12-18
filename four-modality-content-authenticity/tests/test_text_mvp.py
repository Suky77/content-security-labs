"""文本单模态 MVP 回归测试。

覆盖纯 TF-IDF 对照基线、与手工 TF-IDF 计算的一致性、域外弃权、
仅辅助复核策略，以及未启用模态的可读错误。
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.decision import apply_quality_gate, assess
from core.errors import UnsupportedModalityError
from core.pipeline import AnalysisPipeline
from core.schema import Modality, RecommendedAction, Verdict
from detectors import TextTFIDFDetector, build_default_registry

ENGLISH_SAMPLE = (
    "The committee reviewed the annual budget and published a summary for "
    "residents on Tuesday. "
) * 16


class TextMvpRegistryTests(unittest.TestCase):
    def test_baseline_registry_is_text_only(self) -> None:
        registry = build_default_registry("text_baseline")
        self.assertEqual(registry.modalities(), [Modality.TEXT])
        self.assertIsInstance(registry.get(Modality.TEXT), TextTFIDFDetector)
        with self.assertRaises(UnsupportedModalityError):
            registry.get(Modality.IMAGE)

    def test_text_mvp_import_does_not_load_heavy_backbones(self) -> None:
        code = (
            "import sys; import detectors.text_tfidf; "
            "print('torch' in sys.modules, 'transformers' in sys.modules)"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "False False")


class TextMvpPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.pipeline = AnalysisPipeline(
            build_default_registry("text_baseline"),
            artifacts_root=self.tmp / "artifacts",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_tfidf_probability_matches_manual_calculation(self) -> None:
        path = self.tmp / "english.txt"
        path.write_text(ENGLISH_SAMPLE, encoding="utf-8")
        report = self.pipeline.analyze(path)

        bundle = joblib.load(ROOT / "models" / "p2" / "text_model.joblib")
        features = sparse.hstack([
            bundle["word_vectorizer"].transform([ENGLISH_SAMPLE]),
            bundle["char_vectorizer"].transform([ENGLISH_SAMPLE]),
        ], format="csr")
        expected = float(bundle["tfidf_clf"].predict_proba(features)[0, 1])

        self.assertEqual(report.detector, "text.tfidf-lr")
        self.assertEqual(set(report.evidence["signals"]), {"tfidf_prob"})
        self.assertAlmostEqual(
            report.evidence["signals"]["tfidf_prob"], expected, places=10
        )
        self.assertEqual(report.evidence["calibrator"], "identity-v0")
        self.assertIs(report.recommended_action, RecommendedAction.MANUAL_REVIEW)
        self.assertTrue(report.evidence["quality_flags"]["advisory_only"])
        self.assertFalse(report.evidence["quality_flags"]["text_short"])
        self.assertFalse(report.evidence["quality_flags"]["text_very_short"])
        out_dir = self.tmp / "artifacts" / report.sid
        for name in ("signals.json", "evidence.txt", "report.json"):
            self.assertTrue((out_dir / name).is_file(), name)

    def test_chinese_demo_is_out_of_domain_and_abstains(self) -> None:
        report = self.pipeline.analyze(ROOT / "data" / "demo" / "text_real.txt")
        self.assertTrue(report.evidence["quality_flags"]["text_non_latin_dominant"])
        self.assertIs(report.verdict, Verdict.SUSPICIOUS)
        self.assertTrue(report.abstain)
        self.assertIn("非拉丁字符", report.abstain_reason)
        self.assertIs(report.recommended_action, RecommendedAction.MANUAL_REVIEW)

    def test_cli_rejects_modality_outside_text_mvp(self) -> None:
        env = dict(
            os.environ,
            MMDET_DETECTOR_MODE="text_baseline",
            MMDET_ARTIFACTS_DIR=str(self.tmp / "cli_artifacts"),
            PYTHONIOENCODING="utf-8",
        )
        completed = subprocess.run(
            [
                sys.executable, "-B", "-m", "app.cli", "analyze",
                "--input", str(ROOT / "data" / "demo" / "image_ai.png"),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("输入错误", completed.stderr)
        self.assertIn("当前可用：text", completed.stderr)


class TextMvpDecisionTests(unittest.TestCase):
    def test_non_latin_flag_forces_review_even_if_score_is_confident(self) -> None:
        base = assess(0.99, None)
        gated = apply_quality_gate(base, {"text_non_latin_dominant": True})
        self.assertIs(gated.verdict, Verdict.SUSPICIOUS)
        self.assertTrue(gated.abstain)
        self.assertIs(gated.recommended_action, RecommendedAction.MANUAL_REVIEW)
        self.assertIn("非拉丁字符", gated.abstain_reason)

    def test_advisory_only_downgrades_automatic_block(self) -> None:
        base = assess(0.99, None)
        gated = apply_quality_gate(base, {"advisory_only": True})
        self.assertIs(gated.verdict, Verdict.AI_GENERATED)
        self.assertIs(gated.recommended_action, RecommendedAction.MANUAL_REVIEW)
        self.assertFalse(gated.abstain)


if __name__ == "__main__":
    unittest.main(verbosity=2)
