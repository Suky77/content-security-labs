"""视频线轻量回归：P3 融合规则与模式注册；常规自检不加载 CLIP。"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.errors import DetectorError, UnsupportedModalityError
from core.fusion import fuse_probability_matrix
from core.schema import Modality
from detectors import build_default_registry
from detectors.video_primary import (
    VideoClipBaselineDetector,
    VideoPrimaryDetector,
    fuse_p3_scores,
)


class VideoPrimaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = json.loads(
            (ROOT / "models" / "p3" / "fusion_policy.json").read_text(
                encoding="utf-8"
            )
        )["video"]

    def test_p3_fusion_matches_saved_weights_and_branch_order(self) -> None:
        scores = {"stats": 0.2, "clip_prob": 0.8, "frame_prob": 0.9}
        fused, branches, weights, intercept = fuse_p3_scores(scores, self.policy)
        self.assertEqual(branches, ["stats", "clip_prob", "frame_prob"])
        expected = float(fuse_probability_matrix(
            np.asarray([[0.2, 0.8, 0.9]]), weights, intercept
        )[0])
        self.assertAlmostEqual(fused, expected, places=12)
        self.assertGreater(fused, 0.8)

    def test_missing_required_branch_fails_loudly(self) -> None:
        with self.assertRaisesRegex(DetectorError, "缺少必需分支"):
            fuse_p3_scores({"clip_prob": 0.8, "frame_prob": 0.9}, self.policy)

    def test_single_modality_registration_and_no_heavy_import(self) -> None:
        primary = build_default_registry("video")
        baseline = build_default_registry("video_baseline")
        self.assertIsInstance(primary.get(Modality.VIDEO), VideoPrimaryDetector)
        self.assertIsInstance(
            baseline.get(Modality.VIDEO), VideoClipBaselineDetector
        )
        self.assertEqual(primary.modalities(), [Modality.VIDEO])
        with self.assertRaises(UnsupportedModalityError):
            primary.get(Modality.AUDIO)
        code = (
            "import sys; import detectors.video_primary; "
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
