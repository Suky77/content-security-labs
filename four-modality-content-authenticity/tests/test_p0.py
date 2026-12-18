"""P0 契约与端到端测试。

覆盖点（与"验收标准"一一对应）：
    1. 魔数/扩展名/文本启发式能否正确路由四种模态；
    2. 未知二进制是否明确报错；
    3. 样本哈希、SID、质量告警是否稳定；
    4. 决策的三分数、弃权、真实性、风险与处置是否符合设计；
    5. 融合在单信号/多信号/无权重时是否退化正确；
    6. 流水线能否产出四层报告并把证据落盘；
    7. CLI 的 JSON 输出、错误退出码与批量汇总是否可用。

运行：
    python -m unittest discover -s tests -v
或：
    python -m app.cli selftest
"""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
import zlib
from pathlib import Path

# 允许从任意当前目录运行测试
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.decision import assess
from core.errors import UnsupportedModalityError
from core.fusion import fuse_probabilities
from core.input_adapter import detect_modality, read_sample
from core.pipeline import AnalysisPipeline
from core.registry import DetectorRegistry
from core.schema import (
    Modality,
    RecommendedAction,
    RiskLevel,
    SignalSet,
    Verdict,
)
from detectors import build_dummy_registry


def make_png(width: int, height: int) -> bytes:
    """生成一张纯色 PNG，避免测试依赖 Pillow。

    PNG 结构：8 字节签名 + IHDR + IDAT + IEND；每个块为
    长度(4) + 类型(4) + 数据 + CRC(4)。
    """
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    # 每行开头 1 字节为过滤器类型（0=None），随后 RGB 三通道
    row = b"\x00" + bytes([80, 120, 200]) * width
    raw_pixels = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_pixels, 9))
        + chunk(b"IEND", b"")
    )


def make_wav(duration: float = 2.0, rate: int = 16000) -> bytes:
    """生成指定时长的 16-bit 单声道 WAV（静音），用于质量探针测试。

    使用内存缓冲区而不是临时文件，避免 Windows 上文件句柄未关闭导致删除失败。
    """
    frames = b"\x00\x00" * int(duration * rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames)
    return buffer.getvalue()


def make_mp4_header() -> bytes:
    """构造仅含 ftyp 的 MP4 文件头，足以让魔数识别为视频。"""
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64


class TempWorkspace(unittest.TestCase):
    """为每个测试提供独立临时目录，并在结束后清理。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, name: str, data: bytes) -> Path:
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def write_text(self, name: str, text: str) -> Path:
        return self.write(name, text.encode("utf-8"))


class ModalityDetectionTests(TempWorkspace):
    def test_png_magic_overrides_unknown_extension(self) -> None:
        path = self.write("sample.bin", make_png(32, 32))
        decision = detect_modality(path)
        self.assertIs(decision.modality, Modality.IMAGE)
        self.assertIn("PNG", decision.reason)

    def test_text_by_extension(self) -> None:
        path = self.write_text("sample.txt", "这是一个文本测试。" * 20)
        self.assertIs(detect_modality(path).modality, Modality.TEXT)

    def test_text_by_heuristic_without_extension(self) -> None:
        path = self.write_text("sample.dat", "没有扩展名映射的文本内容。" * 20)
        self.assertIs(detect_modality(path).modality, Modality.TEXT)

    def test_wav_magic(self) -> None:
        path = self.write("sample.wav", make_wav(1.0))
        self.assertIs(detect_modality(path).modality, Modality.AUDIO)

    def test_mp4_magic(self) -> None:
        path = self.write("sample.mp4", make_mp4_header())
        self.assertIs(detect_modality(path).modality, Modality.VIDEO)

    def test_unknown_binary_is_rejected(self) -> None:
        path = self.write("sample.bin", b"\x00\x01\x02\x03" * 64)
        with self.assertRaises(UnsupportedModalityError):
            detect_modality(path)

    def test_explicit_override_wins(self) -> None:
        path = self.write("sample.bin", make_png(32, 32))
        decision = detect_modality(path, override=Modality.TEXT)
        self.assertIs(decision.modality, Modality.TEXT)
        self.assertIn("显式指定", decision.reason)


class SampleQualityTests(TempWorkspace):
    def test_hash_and_sid_are_stable(self) -> None:
        path = self.write_text("sample.txt", "内容稳定的测试文本。" * 20)
        first = read_sample(path)
        second = read_sample(path)
        self.assertEqual(first.sid, second.sid)
        self.assertTrue(first.sid.startswith("text_"))
        self.assertEqual(len(first.sha256), 64)
        self.assertEqual(first.sha256, second.sha256)

    def test_low_resolution_warning(self) -> None:
        path = self.write("tiny.png", make_png(1, 1))
        sample = read_sample(path)
        self.assertEqual((sample.quality.width, sample.quality.height), (1, 1))
        self.assertTrue(any("偏小" in warning for warning in sample.quality.warnings))

    def test_short_text_warning(self) -> None:
        path = self.write_text("short.txt", "hi")
        sample = read_sample(path)
        self.assertTrue(any("字符" in warning for warning in sample.quality.warnings))

    def test_wav_duration_is_parsed(self) -> None:
        path = self.write("sample.wav", make_wav(2.0))
        sample = read_sample(path)
        self.assertAlmostEqual(sample.quality.duration_s or 0.0, 2.0, places=2)
        self.assertEqual(sample.quality.sample_rate, 16000)


class DecisionTests(unittest.TestCase):
    def test_real_sample_passes(self) -> None:
        result = assess(0.05, 0.0)
        self.assertIs(result.verdict, Verdict.REAL)
        self.assertIs(result.risk_level, RiskLevel.LOW)
        self.assertIs(result.recommended_action, RecommendedAction.PASS)
        self.assertFalse(result.abstain)

    def test_ai_sample_blocks_when_confident(self) -> None:
        result = assess(0.95, 0.0)
        self.assertIs(result.verdict, Verdict.AI_GENERATED)
        self.assertIs(result.risk_level, RiskLevel.HIGH)
        self.assertGreaterEqual(result.confidence, 0.8)
        self.assertIs(result.recommended_action, RecommendedAction.BLOCK)

    def test_boundary_sample_abstains(self) -> None:
        result = assess(0.50, 0.0)
        self.assertIs(result.verdict, Verdict.SUSPICIOUS)
        self.assertTrue(result.abstain)
        self.assertIs(result.recommended_action, RecommendedAction.MANUAL_REVIEW)
        self.assertNotEqual(result.risk_level, RiskLevel.LOW)

    def test_tamper_score_can_win(self) -> None:
        result = assess(0.30, 0.90)
        self.assertIs(result.verdict, Verdict.TAMPERED)
        self.assertIs(result.risk_level, RiskLevel.HIGH)
        self.assertEqual(result.scores[Verdict.TAMPERED], 0.9)

    def test_scores_sum_to_one(self) -> None:
        result = assess(0.37, 0.21)
        self.assertAlmostEqual(sum(result.scores.values()), 1.0, places=3)

    def test_authenticity_formula(self) -> None:
        result = assess(0.6, 0.3)
        self.assertAlmostEqual(result.authenticity, 1.0 - max(0.6, 0.3), places=4)


class FusionTests(unittest.TestCase):
    def test_single_probability_is_returned(self) -> None:
        self.assertAlmostEqual(fuse_probabilities({"a": 0.8}, {"a": 1.0}), 0.8, places=6)

    def test_equal_weights_opposite_scores_cancel(self) -> None:
        value = fuse_probabilities({"a": 0.9, "b": 0.1}, {"a": 1.0, "b": 1.0})
        self.assertAlmostEqual(value, 0.5, places=6)

    def test_zero_weight_ignores_signal(self) -> None:
        value = fuse_probabilities({"a": 0.9, "b": 0.1}, {"a": 1.0, "b": 0.0})
        self.assertAlmostEqual(value, 0.9, places=6)

class PipelineTests(TempWorkspace):
    def test_end_to_end_report_and_artifacts(self) -> None:
        path = self.write_text("sample.txt", "端到端测试文本。" * 30)
        pipeline = AnalysisPipeline(
            build_dummy_registry(),
            artifacts_root=self.tmp / "artifacts",
        )
        report = pipeline.analyze(path)

        self.assertIsInstance(report.verdict, Verdict)
        self.assertIsInstance(report.risk_level, RiskLevel)
        self.assertTrue(0.0 <= report.confidence <= 1.0)
        self.assertTrue(0.0 <= report.authenticity <= 1.0)
        self.assertEqual(report.detector, "text.dummy")
        self.assertIn("signals", report.evidence)
        self.assertIn("artifacts", report.evidence)

        out_dir = self.tmp / "artifacts" / report.sid
        self.assertTrue((out_dir / "signals.json").exists())
        self.assertTrue((out_dir / "evidence.txt").exists())
        self.assertTrue((out_dir / "report.json").exists())

        payload = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        self.assertIn("verdict", payload)
        self.assertIn("confidence", payload)
        self.assertIn("evidence", payload)
        self.assertIn("authenticity", payload)

    def test_pipeline_uses_detector_p_ai_directly(self) -> None:
        class FixedTextDetector:
            modality = Modality.TEXT
            name = "text.fixed"
            version = "test"

            def predict(self, sample: object) -> SignalSet:
                return SignalSet(
                    detector=self.name,
                    detector_version=self.version,
                    p_ai=0.83,
                    signals={"auxiliary": 0.10},
                )

        path = self.write_text("direct.txt", "直接使用检测器主概率。" * 20)
        registry = DetectorRegistry()
        registry.register(FixedTextDetector())
        pipeline = AnalysisPipeline(
            registry,
            artifacts_root=self.tmp / "direct_artifacts",
        )
        report = pipeline.analyze(path)

        self.assertAlmostEqual(report.evidence["p_ai_detector"], 0.83, places=4)
        self.assertAlmostEqual(report.evidence["p_ai_calibrated"], 0.83, places=4)
        self.assertNotIn("p_ai_fused", report.evidence)
        self.assertNotIn("signal_weights", report.evidence)


class CliTests(TempWorkspace):
    def _run_cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        env = dict(
            os.environ,
            PYTHONIOENCODING="utf-8",
            # P0 测试固定使用 Dummy 检测器，避免依赖 P2 模型权重
            MMDET_DETECTOR_MODE="dummy",
            # 避免测试产物写进项目 artifacts/，污染真实演示证据
            MMDET_ARTIFACTS_DIR=str(self.tmp / "cli_artifacts"),
        )
        return subprocess.run(
            [sys.executable, "-m", "app.cli", *arguments],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )

    def test_analyze_json(self) -> None:
        path = self.write_text("sample.txt", "CLI JSON 输出测试。" * 30)
        completed = self._run_cli("analyze", "--input", str(path))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        for key in ("verdict", "confidence", "authenticity", "evidence"):
            self.assertIn(key, payload)

    def test_analyze_text_format(self) -> None:
        path = self.write_text("sample.txt", "CLI 文本输出测试。" * 30)
        completed = self._run_cli("analyze", "--input", str(path), "--format", "text")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("① 真伪判定", completed.stdout)
        self.assertIn("④ 综合评估", completed.stdout)

    def test_unsupported_input_exit_code(self) -> None:
        path = self.write("sample.bin", b"\x00\x01\x02\x03" * 64)
        completed = self._run_cli("analyze", "--input", str(path))
        self.assertEqual(completed.returncode, 2)
        self.assertIn("输入错误", completed.stderr)

    def test_batch_summary(self) -> None:
        self.write_text("a.txt", "批量文本测试。" * 30)
        self.write("b.png", make_png(32, 32))
        out_dir = self.tmp / "batch_out"
        completed = self._run_cli(
            "batch", "--input", str(self.tmp), "--out", str(out_dir)
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["ok"], 2)
        self.assertEqual(summary["failed"], 0)
        self.assertTrue((out_dir / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
