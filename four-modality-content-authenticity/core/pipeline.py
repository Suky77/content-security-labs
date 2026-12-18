"""端到端流水线编排。

功能：
    把各模块串成一条固定链路：
        读取/识别输入 → 选择检测器 → 检测 → 概率校准
        → 决策与综合评估 → 写证据 → 生成四层报告。

原理：
    流水线只依赖接口（DetectorRegistry / Calibrator / schema），
    不关心检测器内部是 Dummy、sklearn 还是 PyTorch。这样 P2/P3 替换模型时，
    只需在组装处换实例，链路的顺序、输出格式与证据目录都不变。

作用：
    - 给 CLI、批处理、后续评测脚本提供唯一入口 ``analyze()``；
    - 自动把每次分析的中间结果落盘，满足"证据可追溯"要求；
    - 统一处理质量告警合并、耗时统计与异常上下文。
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from core.base import Detector
from core.calibration import Calibrator, IdentityCalibrator
from core.config import ARTIFACTS_DIR
from core.decision import apply_quality_gate, assess, render_explanation
from core.errors import DetectorError, PipelineError
from core.fusion import clamp01
from core.input_adapter import read_sample
from core.registry import DetectorRegistry
from core.schema import Modality, Report
from evidence.writer import display_path, write_evidence, write_report


class AnalysisPipeline:
    """多模态分析流水线。"""

    def __init__(
        self,
        registry: DetectorRegistry,
        artifacts_root: Path = ARTIFACTS_DIR,
        calibrator: Calibrator | None = None,
    ) -> None:
        self.registry = registry
        self.artifacts_root = Path(artifacts_root)
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.calibrator = calibrator or IdentityCalibrator()

    def _select_detector(self, modality: Modality) -> Detector:
        """按模态取检测器；未注册时由注册表抛出 DetectorError。"""
        return self.registry.get(modality)

    def analyze(
        self,
        path: str | Path,
        modality_override: Modality | None = None,
    ) -> Report:
        """分析单个文件，返回完整四层报告。

        Args:
            path: 输入文件路径。
            modality_override: 可选的模态覆盖（用于扩展名误导或特殊演示）。

        Raises:
            InputError: 输入不可读/为空/过大/无法识别模态。
            DetectorError: 检测器缺失或执行失败。
        """
        started = time.perf_counter()

        # 1) 输入适配：统一成 Sample，后续所有模块不再直接碰文件系统
        sample = read_sample(path, override=modality_override)

        # 2) 路由与检测：检测器可能抛出任何第三方异常，这里统一包装，
        #    避免 CLI 把 PyTorch/OpenCV 的原始堆栈直接展示给使用者
        detector = self._select_detector(sample.modality)
        try:
            raw = detector.predict(sample)
        except PipelineError:
            raise
        except Exception as exc:  # pragma: no cover - 具体异常类型由第三方库决定
            raise DetectorError(
                f"检测器 {detector.name} 处理 {sample.path.name} 失败：{exc}"
            ) from exc

        # 3) 直接使用检测器主概率；系统层不再做多信号/跨模态融合
        p_ai_detector = clamp01(raw.p_ai)

        # 4) 校准：按模态选择各自的校准器（无配置时回退恒等映射）
        modality_value = sample.modality.value
        p_ai = clamp01(
            self.calibrator.calibrate(p_ai_detector, modality=modality_value)
        )
        # 当前只有视频会产生 p_tamper，视频校准器为 identity-v0。
        # 若未来改用非恒等 AI 校准器，需要单独验证篡改概率的校准语义，
        # 不能直接假设它与 P(AI) 共用同一条校准曲线。
        p_tamper = (
            None
            if raw.p_tamper is None
            else clamp01(
                self.calibrator.calibrate(
                    raw.p_tamper, modality=modality_value
                )
            )
        )

        # 5) 决策与综合评估：
        #    S1 的主辅证据锚定规则（anchor）经离线复评无优化效果，已归档；
        #    最终代码只保留旧 assess + 质量门控，行为更简单、可复现。
        decision_policy = "direct-p-ai"
        assessment = assess(p_ai, p_tamper)
        assessment = apply_quality_gate(assessment, raw.quality_flags)

        # 6) 合并质量告警（输入层 + 检测器层），去重后随报告输出
        for warning in raw.quality_warnings:
            sample.quality.add_warning(warning)

        # 7) 写证据：先写原始信号摘要，再组装报告，最后写 report.json
        out_dir, artifact_paths = write_evidence(sample, raw, self.artifacts_root)
        # P2 检测器会自己生成 ELA/FFT/token 热图等证据，这里合并去重
        for extra in raw.evidence.get("artifacts", []):
            if extra not in artifact_paths:
                artifact_paths.append(str(extra))
        report_path = display_path(out_dir / "report.json")
        artifact_paths.append(report_path)

        # 自动模式下共享一个按模态分发的校准器包装器；证据里应记录该模态
        # 实际生效的校准器（例如图像默认回退 identity），而不是包装器总名。
        calibrator_name = self.calibrator.name
        if hasattr(self.calibrator, "describe"):
            described = self.calibrator.describe()
            if modality_value in described:
                calibrator_name = described[modality_value]
            elif hasattr(self.calibrator, "default"):
                calibrator_name = self.calibrator.default.name

        evidence = {
            "detector": raw.detector,
            "signals": dict(raw.signals),
            "p_ai_detector": round(raw.p_ai, 4),
            "p_ai_calibrated": round(p_ai, 4),
            "p_tamper_calibrated": None if p_tamper is None else round(p_tamper, 4),
            "quality_flags": dict(raw.quality_flags),
            "decision_policy": decision_policy,
            "text_clues": list(raw.text_clues),
            "notes": list(raw.notes),
            "detector_evidence": dict(raw.evidence),
            "calibrator": calibrator_name,
            "artifacts": artifact_paths,
        }

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        report = Report(
            sid=sample.sid,
            input_path=str(sample.path),
            modality=sample.modality,
            verdict=assessment.verdict,
            confidence=assessment.confidence,
            authenticity=assessment.authenticity,
            risk_level=assessment.risk_level,
            recommended_action=assessment.recommended_action,
            abstain=assessment.abstain,
            abstain_reason=assessment.abstain_reason,
            explanation=render_explanation(assessment, raw.text_clues),
            evidence=evidence,
            quality=sample.quality,
            scores={name.value: value for name, value in assessment.scores.items()},
            latency_ms=max(0, elapsed_ms),
            analyzed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            detector=raw.detector,
        )

        # 8) 落盘最终报告（report.json 中也包含自身路径，便于证据链索引）
        write_report(report, out_dir)
        return report
