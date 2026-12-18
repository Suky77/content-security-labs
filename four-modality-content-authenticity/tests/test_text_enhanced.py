"""英文文本主方案的安全封装回归测试。

不实例化 GPT-2，避免常规自检依赖 500+ MB 缓存；真实加载在单独冒烟中验证。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.schema import SignalSet
from detectors import build_default_registry
from detectors.text_enhanced import TextEnhancedDetector, apply_text_safety


def _raw() -> SignalSet:
    return SignalSet(
        detector=TextEnhancedDetector.name,
        detector_version=TextEnhancedDetector.version,
        p_ai=0.97,
        signals={"tfidf_prob": 0.8, "statistical_prob": 0.99, "combined_prob": 0.97},
        quality_flags={"text_short": False, "text_very_short": False},
        text_clues=["原始线索"],
    )


class TextEnhancedSafetyTests(unittest.TestCase):
    def test_english_keeps_score_and_adds_advisory_scope(self) -> None:
        raw = _raw()
        result = apply_text_safety(
            raw,
            "A long English paragraph " * 20,
        )
        self.assertIs(result, raw)
        self.assertAlmostEqual(result.p_ai, 0.97)
        self.assertTrue(result.quality_flags["advisory_only"])
        self.assertNotIn("text_non_latin_dominant", result.quality_flags)
        self.assertEqual(result.evidence["model_role"], "primary_english_text")
        self.assertIn("只在原英文数据域内评估", "".join(result.text_clues))

    def test_non_latin_english_model_is_forced_to_review(self) -> None:
        raw = _raw()
        result = apply_text_safety(raw, "这是一段很长的中文文本。" * 20)
        self.assertTrue(result.quality_flags["text_non_latin_dominant"])
        self.assertTrue(result.quality_flags["advisory_only"])
        self.assertTrue(any("非拉丁字符" in item for item in result.quality_warnings))
        self.assertAlmostEqual(result.p_ai, 0.97)

    def test_unknown_mode_lists_baseline_option(self) -> None:
        with self.assertRaisesRegex(ValueError, "text_baseline"):
            build_default_registry("not-a-real-mode")


if __name__ == "__main__":
    unittest.main(verbosity=2)
