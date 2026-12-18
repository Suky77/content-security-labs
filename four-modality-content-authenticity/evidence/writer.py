"""将单次检测的原始信号、可读摘要和最终报告写入磁盘。

本模块只承担序列化与落盘，不参与检测或决策。证据目录由调用方传入的
``artifacts_root`` 决定，因此单元测试可将其指向临时目录，运行时也可由
``MMDET_ARTIFACTS_DIR`` 指向独立的数据盘。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from core.config import PROJECT_ROOT
from core.schema import Report, Sample, SignalSet


def display_path(path: str | Path) -> str:
    """返回便于写入报告和界面展示的路径。

    项目内的文件使用相对项目根目录的 POSIX 风格路径，避免交付或迁移后
    继续暴露开发机的绝对路径；项目外的文件保留解析后的绝对路径。
    """
    target = Path(path).resolve()
    try:
        return target.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(target)


def _json_default(value: Any) -> Any:
    """兼容 NumPy 标量/数组和 Path，避免诊断数据阻断证据落盘。"""
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"无法序列化类型：{type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        default=_json_default,
    )
    path.write_text(text + "\n", encoding="utf-8")


def _unique(items: Iterable[str]) -> list[str]:
    """保序去重，用于合并输入层与检测器层的质量告警。"""
    return list(dict.fromkeys(str(item) for item in items if str(item).strip()))


def _render_evidence_text(sample: Sample, raw: SignalSet) -> str:
    lines = [
        "多模态内容安全检测系统 · 证据摘要",
        "=" * 44,
        f"样本 ID   : {sample.sid}",
        f"文件      : {sample.path}",
        f"模态      : {sample.modality.zh}（{sample.modality.value}）",
        f"大小      : {sample.size_bytes} 字节",
        f"sha256    : {sample.sha256}",
        f"识别依据  : {sample.meta.get('detected_by', '未记录')}",
        f"检测器    : {raw.detector} {raw.detector_version}",
        f"P(AI生成) : {raw.p_ai:.4f}",
        f"P(篡改)   : {'未实现' if raw.p_tamper is None else f'{raw.p_tamper:.4f}'}",
        "",
        "子信号：",
    ]
    if raw.signals:
        lines.extend(f"  - {name}: {float(value):.4f}" for name, value in raw.signals.items())
    else:
        lines.append("  （无）")

    if raw.text_clues:
        lines.extend(["", "文本线索："])
        lines.extend(f"  - {clue}" for clue in raw.text_clues)

    if raw.notes:
        lines.extend(["", "说明："])
        lines.extend(f"  - {note}" for note in raw.notes)

    warnings = _unique([*sample.quality.warnings, *raw.quality_warnings])
    if warnings:
        lines.extend(["", "质量告警："])
        lines.extend(f"  - {warning}" for warning in warnings)

    lines.extend([
        "",
        f"证据由 {raw.detector} 生成；用于支持判定与人工复核，不等同于因果证明。",
        "图表等附加证据（如有）与 signals.json 位于同一目录。",
    ])
    return "\n".join(lines) + "\n"


def write_evidence(
    sample: Sample,
    raw: SignalSet,
    artifacts_root: str | Path,
) -> tuple[Path, list[str]]:
    """写入 ``signals.json`` 与 ``evidence.txt``，返回目录和证据路径。"""
    out_dir = Path(artifacts_root) / sample.sid
    out_dir.mkdir(parents=True, exist_ok=True)

    signals_path = out_dir / "signals.json"
    evidence_path = out_dir / "evidence.txt"
    _write_json(
        signals_path,
        {
            "_disclaimer": (
                f"证据由 {raw.detector} 生成；用于支持判定与人工复核，"
                "不等同于因果证明。"
            ),
            "sample": sample.to_dict(),
            "signal_set": raw.to_dict(),
        },
    )
    evidence_path.write_text(
        _render_evidence_text(sample, raw),
        encoding="utf-8",
    )
    return out_dir, [display_path(signals_path), display_path(evidence_path)]


def write_report(report: Report, out_dir: str | Path) -> Path:
    """将最终四层报告写入 ``report.json``。"""
    destination = Path(out_dir) / "report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report.to_json() + "\n", encoding="utf-8")
    return destination
