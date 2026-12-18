"""P3 音频证据：Mel 声谱、波形/频段能量、窗口分数与特征贡献。

功能：
    为单条音频生成可直接进实验报告的证据图：
        - ``audio_mel.png``            ：64 带 Mel 声谱（dB）；
        - ``audio_waveform.png``       ：波形 + 低/中/高频段能量占比；
        - ``audio_window_scores.png``  ：2 s 窗口的参考 P(AI) 时间线；
        - ``audio_feature_contrib.png``：DSP 子模型中贡献最大的特征。

原理：
    - Mel 声谱展示“声音的能量在时间-频率上的分布”，TTS 常见谐波结构过于
      规则、气口缺失，可直接肉眼对比；
    - 频段能量是压缩/合成常见痕迹的粗粒度证据；
    - 窗口分数用同一分类头的局部上下文推理，标出最可疑的时间段，
      但报告必须说明它是“参考分数”，不是逐时刻的独立判定；
    - 特征贡献 = 标准化后的特征值 × 逻辑回归系数，正负号表示支持
      “伪造/AI”还是“真实”，数值大小表示影响强弱。

作用：
    满足 PPT 对“证据”层的要求：判定之外，留下可核查、可复现的中间产物。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from evidence.writer import display_path
from stages.p3.audio_features import AGG_NAMES, SAMPLE_RATE

try:  # 证据图是可选能力；缺少 matplotlib 时检测器仍应能给出结论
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


def _mel_figure(result: dict[str, Any], sid: str, out_dir: Path) -> str:
    """Mel 声谱图。"""
    import librosa

    wave = result["wave"]
    mel = librosa.feature.melspectrogram(
        y=wave,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=256,
        n_mels=64,
        fmax=SAMPLE_RATE / 2,
    )
    db = librosa.power_to_db(mel, ref=np.max)
    duration = len(wave) / SAMPLE_RATE

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    image = ax.imshow(
        db,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[0.0, duration, 0, SAMPLE_RATE / 2 / 1000],
    )
    colorbar = fig.colorbar(image, ax=ax, pad=0.01)
    colorbar.set_label("相对能量 (dB)", fontsize=8)
    ax.set_xlabel("时间 (s)", fontsize=9)
    ax.set_ylabel("频率 (kHz)", fontsize=9)
    ax.set_title(f"Mel 声谱（{sid}）", fontsize=11, color=DARK)
    return _save(fig, out_dir / "audio_mel.png")


def _waveform_figure(result: dict[str, Any], sid: str, out_dir: Path) -> str:
    """波形 + 低/中/高频段能量占比。"""
    import librosa

    wave = result["wave"]
    duration = len(wave) / SAMPLE_RATE
    times = np.linspace(0.0, duration, num=len(wave), endpoint=False)

    magnitude = np.abs(librosa.stft(wave, n_fft=1024, hop_length=256))
    power = magnitude ** 2
    frequencies = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=1024)
    total = float(power.sum()) + 1e-12
    low = float(power[frequencies < 500].sum()) / total
    mid = float(power[(frequencies >= 500) & (frequencies < 4000)].sum()) / total
    high = float(power[frequencies >= 4000].sum()) / total

    fig, axes = plt.subplots(
        1, 2, figsize=(8.0, 3.0), gridspec_kw={"width_ratios": [3, 1]}
    )
    axes[0].plot(times, wave, color=DARK, linewidth=0.5)
    axes[0].set_xlabel("时间 (s)", fontsize=9)
    axes[0].set_ylabel("振幅", fontsize=9)
    axes[0].set_title(f"波形（{duration:.2f} s）", fontsize=10, color=DARK)
    axes[0].grid(alpha=0.25)

    bars = axes[1].bar(
        ["低频\n<500", "中频\n0.5–4k", "高频\n>4k"],
        [low, mid, high],
        color=[GREEN, DARK, RED],
        alpha=0.85,
    )
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("能量占比", fontsize=9)
    axes[1].set_title("频段能量", fontsize=10, color=DARK)
    for bar, value in zip(bars, (low, mid, high)):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.0%}",
            ha="center",
            fontsize=8,
        )
    fig.tight_layout()
    return _save(fig, out_dir / "audio_waveform.png")


def _window_figure(
    scores: list[dict[str, float]],
    sid: str,
    out_dir: Path,
) -> str | None:
    """窗口级参考分数时间线。"""
    if not scores:
        return None
    starts = [row["start_s"] for row in scores]
    values = [row["p_ai"] for row in scores]
    best = int(np.argmax(values))

    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.plot(starts, values, color=DARK, marker="o", linewidth=1.4, markersize=4)
    ax.axhline(0.5, color=GRAY, linestyle="--", linewidth=0.9, label="决策阈值 0.5")
    ax.scatter(
        [starts[best]], [values[best]], color=RED, s=48, zorder=3,
        label=f"最可疑窗口 {starts[best]:.1f}s",
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("窗口起点 (s)", fontsize=9)
    ax.set_ylabel("参考 P(AI 生成)", fontsize=9)
    ax.set_title(f"逐窗口参考分数（{sid}）", fontsize=11, color=DARK)
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    return _save(fig, out_dir / "audio_window_scores.png")


def _contribution_figure(
    result: dict[str, Any],
    bundle: dict[str, Any],
    sid: str,
    out_dir: Path,
) -> str | None:
    """DSP 子模型的特征贡献条形图（wav2vec2 维度太高不做逐维展示）。"""
    model = bundle.get("models", {}).get("dsp")
    if model is None or result.get("dsp") is None:
        return None

    vector = model["scaler"].transform(np.atleast_2d(result["dsp"]))
    coefficients = model["clf"].coef_[0]
    contributions = vector[0] * coefficients
    order = np.argsort(np.abs(contributions))[::-1][:10]
    names = [AGG_NAMES[index] for index in order]
    values = contributions[order]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = [RED if value > 0 else GREEN for value in values]
    ax.barh(range(len(values)), values, color=colors, alpha=0.85)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0.0, color=GRAY, linewidth=0.8)
    ax.set_xlabel("贡献 = 标准化特征 × 逻辑回归系数", fontsize=9)
    ax.set_title(
        f"DSP 子模型主要特征贡献（{sid}）\n红色支持“伪造/AI”，绿色支持“真实”",
        fontsize=10, color=DARK,
    )
    fig.tight_layout()
    return _save(fig, out_dir / "audio_feature_contrib.png")


def audio_evidence(
    result: dict[str, Any],
    sid: str,
    bundle: dict[str, Any],
    scores: list[dict[str, float]],
    out_dir: Path,
) -> list[str]:
    """生成全部可用证据图，返回项目根相对路径列表。"""
    if plt is None:
        return []

    paths: list[str] = []
    paths.append(_mel_figure(result, sid, out_dir))
    paths.append(_waveform_figure(result, sid, out_dir))
    window_path = _window_figure(scores, sid, out_dir)
    if window_path:
        paths.append(window_path)
    contribution_path = _contribution_figure(result, bundle, sid, out_dir)
    if contribution_path:
        paths.append(contribution_path)
    return paths
