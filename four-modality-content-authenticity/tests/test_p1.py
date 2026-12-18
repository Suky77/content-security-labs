"""P1 数据工具单元测试。

覆盖：
    - dHash 的确定性、长度与不同图片的区分能力；
    - 汉明距离计算；
    - 5 折分层的类别平衡与“每个 sid 只出现一次”；
    - 短文本质量告警。

测试不读取真实数据集，全部使用临时目录与合成图片，便于任何机器运行。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image

from core.data_quality import (
    assign_folds,
    dhash,
    hamming_hex,
    probe_text,
    split_counts,
)


class DataQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _image(self, name: str, color: tuple[int, int, int], gradient: bool = False) -> Path:
        image = Image.new("RGB", (32, 32), color)
        if gradient:
            pixels = image.load()
            for y in range(32):
                for x in range(32):
                    pixels[x, y] = (x * 8 % 256, y * 8 % 256, 128)
        path = self.tmp / name
        image.save(path)
        return path

    def test_dhash_is_deterministic(self) -> None:
        path = self._image("a.png", (10, 20, 30))
        self.assertEqual(dhash(path), dhash(path))
        self.assertEqual(len(dhash(path)), 16)

    def test_dhash_differs_for_different_images(self) -> None:
        first = self._image("solid.png", (0, 0, 0))
        striped = self.tmp / "striped.png"
        image = Image.new("RGB", (64, 64), (0, 0, 0))
        pixels = image.load()
        for y in range(64):
            for x in range(64):
                pixels[x, y] = (255, 255, 255) if (x // 8) % 2 else (0, 0, 0)
        image.save(striped)
        self.assertNotEqual(dhash(first), dhash(striped))

    def test_hamming_distance(self) -> None:
        self.assertEqual(hamming_hex("0000000000000000", "0000000000000000"), 0)
        self.assertEqual(hamming_hex("0000000000000000", "0000000000000003"), 2)
        self.assertEqual(hamming_hex("ffffffffffffffff", "0000000000000000"), 64)

    def test_short_text_warning(self) -> None:
        path = self.tmp / "short.txt"
        path.write_text("too short", encoding="utf-8")
        result = probe_text(path)
        self.assertIn("text_too_short", result["flags"])
        self.assertEqual(result["char_count"], 9)


class FoldTests(unittest.TestCase):
    def test_balanced_and_no_duplicate_assignment(self) -> None:
        rows = []
        for label in ("real", "fake"):
            for index in range(50):
                rows.append({
                    "sid": f"text_{label}_{index}",
                    "modality": "text",
                    "label": label,
                })
        assignments = assign_folds(rows, n_splits=5, seed=2026)
        self.assertEqual(len(assignments), 100)
        counts = split_counts(rows, assignments)
        for label in ("real", "fake"):
            values = [counts[str(fold)].get(f"text|{label}", 0) for fold in range(5)]
            self.assertEqual(values, [10, 10, 10, 10, 10])

    def test_same_seed_same_result(self) -> None:
        rows = [{"sid": f"s{i}", "modality": "audio", "label": "real"} for i in range(25)]
        first = assign_folds(rows, seed=2026)
        second = assign_folds(rows, seed=2026)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main(verbosity=2)
