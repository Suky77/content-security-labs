"""命令行入口。

功能：
    - ``analyze``：分析单个文件，输出四层 JSON 或中文文本；
    - ``batch``  ：批量分析目录，生成逐文件报告、summary.json 与 summary.csv；
    - ``selftest``：运行测试套件，作为交付前的回归自检命令。

默认 ``auto``：按文件类型自动选择四种主方案之一，且只懒加载该模态。
可用 ``MMDET_DETECTOR_MODE`` 显式指定 `text`、`image`、`video`、`audio`；
带 `*_baseline` 的模式仅用于内部对照，Dummy 链路用 ``dummy``。

原理：
    CLI 只负责"参数解析 + 展示 + 退出码"，真正的流程在 ``AnalysisPipeline``。
    因此同一套能力可以直接被批处理、FastAPI 或 Streamlit 复用，
    不会出现"网页能跑、命令行跑不了"的双份逻辑。

作用：
    满足"可运行系统 + 使用说明"的交付要求；退出码区分输入错误（2）
    与系统错误（3），便于脚本化调用和批处理统计。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import ARTIFACTS_DIR, PROJECT_ROOT
from core.errors import InputError, PipelineError, UnsupportedModalityError
from core.pipeline import AnalysisPipeline
from core.schema import Modality, Report
from detectors import build_default_registry


def _configure_stdio() -> None:
    """尽量把标准输出/错误切到 UTF-8，避免 Windows 控制台出现中文乱码。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def build_pipeline() -> AnalysisPipeline:
    """组装当前模式的流水线。

    auto / text 模式只给文本主方案装配匹配的温度校准器；图像、视频、音频
    和所有基线均保持 identity，不使用任何旧的多模态校准器。
    """
    from core.calibration import IdentityCalibrator, ModalityCalibrators

    calibrator = IdentityCalibrator()
    selected = os.environ.get("MMDET_DETECTOR_MODE", "auto")
    calibrator_path = PROJECT_ROOT / "models" / "p3" / "text_calibrator.joblib"
    if selected in {"auto", "text"} and calibrator_path.exists():
        try:
            import joblib

            calibrator = ModalityCalibrators({"text": joblib.load(calibrator_path)})
        except Exception as exc:
            print(
                "[警告] 校准器加载失败，已回退 identity："
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
    return AnalysisPipeline(
        build_default_registry(selected),
        calibrator=calibrator,
    )


def _report_to_text(report: Report) -> str:
    """把四层 JSON 渲染成适合终端演示/截图的中文摘要。"""
    lines = [
        "=" * 64,
        {
            "text.tfidf-style-gpt2": "内容真实性与风险提示 · 英文文本主方案",
            "text.tfidf-lr": "内容真实性与风险提示 · 文本基线（仅对照）",
            "image.forensics-clip": "内容真实性与风险提示 · 图像主方案（域内）",
            "image.forensic-lr": "内容真实性与风险提示 · 图像基线（仅对照）",
            "video.p3-fusion": "内容真实性与风险提示 · 视频主方案（UADFV 域内）",
            "video.clip-frame": "内容真实性与风险提示 · 视频基线（仅对照）",
            "audio.wav2vec-linear": "内容真实性与风险提示 · 音频主方案（域内）",
            "audio.dsp-lr": "内容真实性与风险提示 · 音频基线（仅对照）",
        }.get(report.detector, "内容真实性与风险提示"),
        "=" * 64,
        f"文件        : {report.input_path}",
        f"样本 ID     : {report.sid}",
        f"模态        : {report.modality.zh}（{report.modality.value}）",
        f"检测器      : {report.detector}",
        "-" * 64,
        f"① 真伪判定  : {report.verdict.value}",
        f"② 置信度    : {report.confidence:.2f}",
        "③ 证据      :",
    ]

    signals: dict[str, float] = report.evidence.get("signals", {})
    if signals:
        for name, value in signals.items():
            lines.append(f"   · 子信号 {name} = {value:.4f}")
    for clue in report.evidence.get("text_clues", [])[:6]:
        lines.append(f"   · {clue}")
    artifacts = report.evidence.get("artifacts", [])
    if artifacts:
        lines.append("   · 证据文件：")
        for path in artifacts:
            lines.append(f"       - {path}")

    lines.extend([
        f"④ 综合评估  : 真实性 {report.authenticity:.2f} | "
        f"风险 {report.risk_level.value} | 建议 {report.recommended_action.value}",
        "类别分数    : "
        + "，".join(f"{name}={value:.2f}" for name, value in report.scores.items()),
        f"说明        : {report.explanation}",
    ])
    if report.abstain:
        lines.append(f"弃权原因    : {report.abstain_reason}")
    if report.quality.warnings:
        lines.append("质量告警    :")
        for warning in report.quality.warnings:
            lines.append(f"   - {warning}")

    lines.append(f"耗时        : {report.latency_ms} ms")
    lines.append("=" * 64)
    return "\n".join(lines)


def _write_text(path: Path, content: str) -> None:
    """写文本文件并自动创建父目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _cmd_analyze(args: argparse.Namespace) -> int:
    """单文件分析：输出到 stdout，可选另存文件。"""
    modality = Modality(args.modality) if args.modality else None
    pipeline = build_pipeline()
    report = pipeline.analyze(args.input, modality_override=modality)

    content = _report_to_text(report) if args.format == "text" else report.to_json()
    print(content)

    if args.out is not None:
        out_path = Path(args.out)
        if out_path.is_dir():
            suffix = "txt" if args.format == "text" else "json"
            out_path = out_path / f"{report.sid}.{suffix}"
        _write_text(out_path, content + ("\n" if not content.endswith("\n") else ""))
        print(f"已保存：{out_path}", file=sys.stderr)

    return 0


def _iter_input_files(root: Path, recursive: bool) -> list[Path]:
    """列出待分析文件；排序保证批处理结果可复现。"""
    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        (item for item in iterator if item.is_file()),
        key=lambda item: str(item).lower(),
    )


def _relative_to(path: Path, parent: Path) -> bool:
    """判断 path 是否位于 parent 内，用于避免批处理把自己的输出再分析一遍。"""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _cmd_batch(args: argparse.Namespace) -> int:
    """批量分析目录，输出逐文件 JSON 与汇总表。

    统计口径：
        ok      ：成功产出四层结果；
        skipped ：无法识别模态（如压缩包、二进制），批处理跳过而非报错；
        failed  ：识别成功但分析失败（属于系统/检测器问题，需要关注）。
    """
    input_dir = Path(args.input)
    if not input_dir.exists() or not input_dir.is_dir():
        raise InputError(f"批量输入不是目录：{input_dir}")

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline()

    results: list[dict[str, Any]] = []
    by_modality: dict[str, int] = {}
    by_verdict: dict[str, int] = {}
    ok_count = skipped_count = failed_count = 0

    for file_path in _iter_input_files(input_dir, args.recursive):
        if _relative_to(file_path, output_dir):
            continue  # 防止重复分析自己刚写出的报告

        row: dict[str, Any] = {"file": str(file_path), "status": ""}
        try:
            report = pipeline.analyze(file_path)
        except UnsupportedModalityError as exc:
            skipped_count += 1
            row.update(status="skipped", error=str(exc))
            print(f"[跳过] {file_path.name}: 无法识别或当前未启用该模态", file=sys.stderr)
            results.append(row)
            continue
        except (InputError, PipelineError) as exc:
            failed_count += 1
            row.update(status="failed", error=str(exc))
            print(f"[失败] {file_path.name}: {exc}", file=sys.stderr)
            results.append(row)
            continue
        except Exception as exc:  # pragma: no cover - 防御性兜底
            failed_count += 1
            row.update(status="failed", error=f"未预期异常：{exc}")
            print(f"[失败] {file_path.name}: {exc}", file=sys.stderr)
            results.append(row)
            continue

        ok_count += 1
        _write_text(output_dir / f"{report.sid}.json", report.to_json() + "\n")
        row.update(
            status="ok",
            sid=report.sid,
            modality=report.modality.value,
            verdict=report.verdict.value,
            confidence=report.confidence,
            authenticity=report.authenticity,
            risk_level=report.risk_level.value,
            recommended_action=report.recommended_action.value,
            error=None,
        )
        results.append(row)
        by_modality[report.modality.value] = by_modality.get(report.modality.value, 0) + 1
        by_verdict[report.verdict.value] = by_verdict.get(report.verdict.value, 0) + 1

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "total": len(results),
        "ok": ok_count,
        "skipped": skipped_count,
        "failed": failed_count,
        "by_modality": by_modality,
        "by_verdict": by_verdict,
        "results": results,
    }
    _write_text(output_dir / "summary.json",
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    csv_fields = ["file", "status", "sid", "modality", "verdict", "confidence",
                  "authenticity", "risk_level", "recommended_action", "error"]
    with (output_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key, "") for key in csv_fields})

    print("=" * 64)
    print(f"批量分析完成：总文件 {len(results)}，成功 {ok_count}，"
          f"跳过 {skipped_count}，失败 {failed_count}")
    print("模态分布：" + ("，".join(f"{k}={v}" for k, v in by_modality.items()) or "无"))
    print("判定分布：" + ("，".join(f"{k}={v}" for k, v in by_verdict.items()) or "无"))
    print(f"结果目录：{output_dir}")
    print("=" * 64)
    return 0 if failed_count == 0 else 1


def _cmd_selftest(_: argparse.Namespace) -> int:
    """运行 tests/ 下的回归测试，返回 0 表示全部通过。"""
    print("运行项目回归测试（unittest）...")
    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(PROJECT_ROOT / "tests"),
        top_level_dir=str(PROJECT_ROOT),
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def build_parser() -> argparse.ArgumentParser:
    """构造 argparse 解析器；子命令与参数在 --help 中可查。"""
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description=(
            "内容真实性与风险提示：默认自动识别并选择四模态主方案；"
            "MMDET_DETECTOR_MODE 可显式指定 text/image/video/audio，*_baseline 仅作对照。"
        ),
    )
    parser.add_argument("--debug", action="store_true", help="显示完整异常堆栈")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="分析单个文件")
    analyze.add_argument("--input", required=True, type=Path, help="输入文件路径")
    analyze.add_argument(
        "--modality",
        choices=[modality.value for modality in Modality],
        help="手动指定模态（默认自动识别）",
    )
    analyze.add_argument(
        "--format",
        choices=["json", "text"],
        default="json",
        help="输出格式：json（默认，机器可读）或 text（终端演示）",
    )
    analyze.add_argument("--out", type=Path, help="另存结果到文件或目录")
    analyze.set_defaults(func=_cmd_analyze)

    batch = subparsers.add_parser("batch", help="批量分析目录")
    batch.add_argument("--input", required=True, type=Path, help="输入目录")
    batch.add_argument(
        "--out",
        type=Path,
        default=ARTIFACTS_DIR / "batch",
        help="结果目录（默认 artifacts/batch）",
    )
    batch.add_argument("--recursive", action="store_true", help="递归遍历子目录")
    batch.set_defaults(func=_cmd_batch)

    selftest = subparsers.add_parser("selftest", help="运行项目回归测试")
    selftest.set_defaults(func=_cmd_selftest)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主函数：统一异常→退出码映射。"""
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130
    except InputError as exc:
        print(f"[输入错误] {exc}", file=sys.stderr)
        return 2
    except PipelineError as exc:
        print(f"[系统错误] {exc}", file=sys.stderr)
        return 3
    except Exception as exc:  # pragma: no cover - 未预期异常
        if args.debug:
            raise
        print(f"[内部错误] {exc}", file=sys.stderr)
        print("可使用 --debug 查看完整堆栈。", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
