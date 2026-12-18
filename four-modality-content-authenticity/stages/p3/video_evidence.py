"""P3 视频证据：逐帧分数时间线与可疑帧。

功能：
    - ``video_timeline.png``：逐帧 P(伪造/AI) 与帧间差异曲线；
    - ``video_suspicious_frames.png``：分数最高的若干帧拼图。

原理：
    时间线把“整体结论”拆回时间轴：如果异常只出现在个别片段，
    最大值聚合与时间线都能显示出来，方便人工复核；
    帧间差异曲线用于提示“时序不连续”这一独立线索（真人视频通常更平滑）。
    可疑帧拼图让复核者直接看到触发高分的画面，避免只有数字没有证据。

作用：
    满足报告对视频“逐帧分数时间线、可疑帧热图”的证据要求；
    图注中明确“帧分数为 1 fps 抽样结果，不代表每一帧都被检测”。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from evidence.writer import display_path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

if plt is not None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

DARK = "#1F4E79"
RED = "#C00000"
GREEN = "#548235"
GRAY = "#666666"


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return display_path(path)


def _frame_diffs(result: dict[str, Any]) -> np.ndarray | None:
    """由预览帧重新计算逐帧差异；没有预览时返回 None。"""
    previews = result.get("previews") or []
    if len(previews) < 2:
        return None
    grays = [np.asarray(image.convert("L"), dtype=np.float32) for image in previews]
    return np.array([
        float(np.abs(grays[index] - grays[index - 1]).mean() / 255.0)
        for index in range(1, len(grays))
    ], dtype=np.float32)


def _timeline(
    result: dict[str, Any],
    frame_probs: np.ndarray,
    sid: str,
    out_dir: Path,
    branch_label: str = "帧级",
) -> str:
    """逐帧概率时间线 + 帧间差异曲线。"""
    times = np.asarray(result["times_s"], dtype=np.float32)
    diffs = _frame_diffs(result)

    rows = 2 if diffs is not None else 1
    fig, axes = plt.subplots(
        rows, 1, figsize=(7.2, 2.6 * rows), sharex=True,
        squeeze=False,
    )
    ax = axes[0, 0]
    ax.plot(times, frame_probs, color=DARK, marker="o", markersize=3, linewidth=1.2)
    ax.axhline(0.5, color=GRAY, linestyle="--", linewidth=0.9, label="阈值 0.5")
    peak = int(np.argmax(frame_probs))
    ax.scatter(
        [times[peak]], [frame_probs[peak]], color=RED, s=44, zorder=3,
        label=f"最高分 {times[peak]:.1f}s",
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("逐帧 P(伪造/AI)", fontsize=9)
    ax.set_title(
        f"逐帧检测时间线（{sid}，{branch_label}）", fontsize=11, color=DARK
    )
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    if diffs is not None:
        ax = axes[1, 0]
        ax.plot(times[1:], diffs, color=RED, linewidth=1.1)
        ax.set_ylabel("帧间平均差异", fontsize=9)
        ax.set_xlabel("时间 (s)", fontsize=9)
        ax.set_title("时序连续性线索（跳变越大越不自然）", fontsize=9, color=DARK)
        ax.grid(alpha=0.25)

    fig.tight_layout()
    return _save(fig, out_dir / "video_timeline.png")


def _suspicious_frames(
    result: dict[str, Any],
    frame_probs: np.ndarray,
    sid: str,
    out_dir: Path,
    top_k: int = 3,
) -> str | None:
    """把分数最高的若干帧拼成一幅图。"""
    previews = result.get("previews") or []
    if not previews:
        return None
    top_k = min(top_k, len(previews))
    order = np.argsort(frame_probs)[::-1][:top_k]
    times = result["times_s"]

    fig, axes = plt.subplots(1, top_k, figsize=(2.8 * top_k, 3.0))
    if top_k == 1:
        axes = [axes]
    for axis, index in zip(axes, order):
        axis.imshow(previews[index])
        axis.set_title(
            f"{times[index]:.1f}s\nP(伪造/AI)={frame_probs[index]:.3f}",
            fontsize=8, color=DARK,
        )
        axis.axis("off")
    fig.suptitle(f"高分可疑帧（{sid}）", fontsize=11, color=DARK, y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir / "video_suspicious_frames.png")


def video_evidence(
    result: dict[str, Any],
    frame_probs: np.ndarray,
    sid: str,
    out_dir: Path,
    branch_label: str = "帧级",
) -> list[str]:
    """生成全部可用视频证据图，返回项目根相对路径。"""
    if plt is None:
        return []
    paths = [_timeline(result, frame_probs, sid, out_dir, branch_label)]
    suspicious = _suspicious_frames(result, frame_probs, sid, out_dir)
    if suspicious:
        paths.append(suspicious)
    return paths
