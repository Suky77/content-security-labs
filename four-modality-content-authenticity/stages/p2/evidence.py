"""P2 证据生成：token 概率热图、TF-IDF 贡献、ELA/FFT、遮挡热图。

功能：
    为单条文本/图像生成可直接放进报告的证据文件：
        文本：token NLL 热图、句长分布、top TF-IDF 贡献词；
        图像：ELA 热图、FFT 频谱与径向曲线、取证特征贡献、遮挡敏感性热图。

原理：
    - token NLL 热图直接展示“哪些 token 让语言模型意外”，对应困惑度证据；
    - TF-IDF 贡献 = 特征值 × 逻辑回归系数，说明哪些词/字符支持哪一类；
    - ELA/FFT 是经典取证证据；
    - 遮挡热图回答“模型关注哪些区域”，模型无关，适用于冻结 CLIP + 线性头。
      标准 Grad-CAM 依赖卷积特征图，不能直接用于 CLIP ViT，因此报告中注明这一替代。

作用：
    让四层输出中的“证据”层真正可核查，而不是只给一个标签。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from stages.p2.inference import image_probabilities, occlusion_map, text_probabilities
from evidence.writer import display_path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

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


def text_evidence(
    text: str,
    sid: str,
    bundle: dict,
    scorer,
    out_dir: Path,
) -> list[str]:
    """生成文本证据，返回可引用路径列表。"""
    if plt is None:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    result = text_probabilities(text, bundle, scorer)
    tokens = result["gpt2_result"]["tokens"]
    nlls = np.asarray(result["gpt2_result"]["nlls"], dtype=np.float32)
    paths: list[str] = []

    # 1) token NLL 热图（取前 120 个 token）
    limit = min(120, len(nlls))
    if limit >= 2:
        fig, ax = plt.subplots(figsize=(15, 2.8))
        image = ax.imshow(
            nlls[:limit].reshape(1, -1),
            aspect="auto",
            cmap="RdYlGn_r",
            vmin=0,
            vmax=max(6.0, float(np.percentile(nlls[:limit], 95))),
        )
        labels = [
            (tokens[index] if index < len(tokens) else "").replace("Ġ", " ")
            for index in range(limit)
        ]
        tick_step = max(1, limit // 20)
        ax.set_xticks(range(0, limit, tick_step))
        ax.set_xticklabels(
            [labels[index][:10] for index in range(0, limit, tick_step)],
            rotation=75, fontsize=7,
        )
        ax.set_yticks([])
        ax.set_title(f"GPT-2 token 负对数似然（sid={sid}）", fontsize=11, color=DARK)
        fig.colorbar(image, ax=ax, fraction=0.018, pad=0.01, label="NLL")
        paths.append(_save(fig, out_dir / "text_token_nll.png"))

    # 2) 句长分布
    from stages.p2.text_features import sentence_lengths

    lengths = sentence_lengths(text)
    if lengths:
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.bar(range(len(lengths)), lengths, color="#2E75B6")
        ax.set_xlabel("句子序号", fontsize=9)
        ax.set_ylabel("词数", fontsize=9)
        ax.set_title("句长分布（burstiness 证据）", fontsize=11, color=DARK)
        ax.spines[["top", "right"]].set_visible(False)
        paths.append(_save(fig, out_dir / "text_sentence_lengths.png"))

    # 3) top TF-IDF 贡献词
    word_vectorizer = bundle["word_vectorizer"]
    word_names = word_vectorizer.get_feature_names_out()
    word_matrix = word_vectorizer.transform([text]).toarray()[0]
    coef = bundle["combined_clf"].coef_[0]
    word_coef = coef[:len(word_names)]
    contributions = word_matrix * word_coef
    nonzero = np.where(np.abs(contributions) > 0)[0]
    nonzero = nonzero[np.argsort(np.abs(contributions[nonzero]))[-20:]]
    if len(nonzero):
        ordered = sorted(
            [(word_names[index], float(contributions[index])) for index in nonzero],
            key=lambda item: item[1],
        )
        labels = [item[0] for item in ordered]
        values = [item[1] for item in ordered]
        fig, ax = plt.subplots(figsize=(9, 4.2))
        colors = [RED if value > 0 else GREEN for value in values]
        ax.barh(labels, values, color=colors)
        ax.axvline(0, color=GRAY, linewidth=0.8)
        ax.set_xlabel("TF-IDF × 逻辑回归系数（正：支持 AI；负：支持真实）", fontsize=8.5)
        ax.set_title("文本判定贡献词", fontsize=11, color=DARK)
        ax.tick_params(axis="y", labelsize=8)
        paths.append(_save(fig, out_dir / "text_top_tokens.png"))
        (out_dir / "text_top_tokens.json").write_text(
            json.dumps(ordered, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        paths.append(display_path(out_dir / "text_top_tokens.json"))

    return paths


def image_evidence(
    image,
    sid: str,
    bundle: dict,
    encoder,
    out_dir: Path,
    with_occlusion: bool = True,
) -> list[str]:
    """生成图像证据，返回可引用路径列表。"""
    if plt is None:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    result = image_probabilities(image, bundle, encoder)
    maps = result["maps"]
    paths: list[str] = []

    # 1) ELA 热图
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.imshow(maps["ela"], cmap="hot")
    ax.set_title("ELA 残差热图", fontsize=11, color=DARK)
    ax.axis("off")
    paths.append(_save(fig, out_dir / "image_ela.png"))

    # 2) FFT 频谱 + 径向曲线
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].imshow(maps["fft"], cmap="magma")
    axes[0].set_title("FFT 对数幅度谱", fontsize=10, color=DARK)
    axes[0].axis("off")
    axes[1].plot(maps["radial"], color="#2E75B6")
    axes[1].set_title("径向平均频谱", fontsize=10, color=DARK)
    axes[1].set_xlabel("频率半径", fontsize=8)
    axes[1].set_ylabel("log 幅度", fontsize=8)
    axes[1].spines[["top", "right"]].set_visible(False)
    paths.append(_save(fig, out_dir / "image_fft.png"))

    # 3) 取证特征贡献
    names = result.get("feature_names") or bundle.get("forensic_names") or []
    forensic_model = bundle["models"]["forensic_std"]
    scaled = forensic_model["scaler"].transform(result["forensic"].reshape(1, -1))[0]
    contribution = scaled * forensic_model["clf"].coef_[0]
    if len(names) == len(contribution):
        order = np.argsort(np.abs(contribution))[-10:]
        labels = [names[index] for index in order]
        values = [float(contribution[index]) for index in order]
        fig, ax = plt.subplots(figsize=(9, 3.8))
        colors = [RED if value > 0 else GREEN for value in values]
        ax.barh(labels, values, color=colors)
        ax.axvline(0, color=GRAY, linewidth=0.8)
        ax.set_title("图像取证特征贡献（正：支持 AI）", fontsize=11, color=DARK)
        ax.tick_params(axis="y", labelsize=8)
        paths.append(_save(fig, out_dir / "image_feature_contrib.png"))

    # 4) 遮挡敏感性热图（可选，计算量较大）
    if with_occlusion:
        drops = occlusion_map(image, bundle, encoder, grid=8)
        fig, ax = plt.subplots(figsize=(5.6, 5.2))
        background = np.asarray(result["standardized"].convert("RGB"))
        ax.imshow(background)
        heat = ax.imshow(drops, cmap="jet", alpha=0.45)
        ax.set_title("遮挡敏感性热图（红：更支持 AI）", fontsize=10, color=DARK)
        ax.axis("off")
        fig.colorbar(heat, ax=ax, fraction=0.035, pad=0.02, label="ΔP(AI)")
        paths.append(_save(fig, out_dir / "image_occlusion.png"))

    return paths
