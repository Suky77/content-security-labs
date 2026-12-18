"""文本检测器（P2 真实实现）。

功能：
    加载 P2 训练好的 TF-IDF + GPT-2/风格混合模型，对任意文本输出：
        - P(AI 生成)；
        - TF-IDF / 统计 / 混合三个子概率；
        - token NLL 热图、句长图、贡献词等证据文件。

原理：
    1. TF-IDF 词级 + 字符级 n-gram 捕捉词汇与风格；
    2. 句长、burstiness、词汇多样性、标点比例等统计特征；
    3. GPT-2 计算 token 负对数似然与困惑度；
    4. 三个逻辑回归子模型给出可比较的概率，主概率由训练阶段选出的方法决定。
    模型 bundle 在 P2 训练脚本中保存；本文件只负责推理与证据落盘。

作用：
    替换 P0 Dummy，成为 CLI 默认文本检测路径；P0 Dummy 仍保留在
    ``detectors/dummy.py``，通过 ``build_dummy_registry()`` 使用。
"""

from __future__ import annotations

import math
from pathlib import Path

import joblib

from core.config import ARTIFACTS_DIR
from core.errors import DetectorError
from core.input_adapter import decode_text
from core.schema import Modality, Sample, SignalSet

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "p2" / "text_model.joblib"


class TextDetector:
    """P2 文本检测器。"""

    modality = Modality.TEXT
    name = "text.tfidf-gpt2"
    version = "0.2.0-p2"

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not Path(model_path).exists():
            raise DetectorError(
                f"找不到文本模型 {model_path}；请先运行 "
                "python scripts/p2_extract_features.py 和 scripts/p2_evaluate.py"
            )
        # 延迟导入：P0 Dummy 模式不需要加载 torch/transformers
        from stages.p2.inference import text_probabilities
        from stages.p2.text_features import GPT2Scorer

        self.bundle = joblib.load(model_path)
        self.scorer = GPT2Scorer()
        self._predict_text = text_probabilities

    def predict(self, sample: Sample) -> SignalSet:
        text, encoding, strict_ok = decode_text(sample.raw)
        if not text.strip():
            raise DetectorError(f"文本为空：{sample.path.name}")

        result = self._predict_text(text, self.bundle, self.scorer)
        probabilities = result["probabilities"]
        gpt2 = result["gpt2_features"]

        # P5 长度门控：实验 3 证明 GPT-2/RoBERTa 类检测器在 <50 token
        # 时极不稳定，50–150 token 仍有明显波动。这里只记录质量标志，
        # 具体处置统一交给 core.policy，避免检测器各自硬编码阈值。
        n_tokens = len(
            self.scorer.tokenizer(text, add_special_tokens=False).input_ids
        )
        quality_flags = {
            "text_very_short": n_tokens < 50,
            "text_short": 50 <= n_tokens < 150,
        }

        clues = [
            f"TF-IDF 子模型 P(AI)={probabilities['tfidf_prob']:.3f}",
            f"统计+GPT-2 子模型 P(AI)={probabilities['statistical_prob']:.3f}",
            f"混合模型 P(AI)={probabilities['combined_prob']:.3f}",
            f"GPT-2 平均 NLL={gpt2[0]:.3f}，困惑度={math.exp(min(float(gpt2[0]), 20.0)):.1f}",
            f"文本编码：{encoding}{'' if strict_ok else '（含替换字符）'}",
            f"GPT-2 token 数={n_tokens}",
        ]

        artifacts: list[str] = []
        try:
            from stages.p2.evidence import text_evidence

            out_dir = Path(ARTIFACTS_DIR) / sample.sid
            artifacts = text_evidence(
                text, sample.sid, self.bundle, self.scorer, out_dir
            )
        except Exception as exc:  # 证据失败不应阻断判定
            clues.append(f"证据生成失败：{type(exc).__name__}")

        return SignalSet(
            detector=self.name,
            detector_version=self.version,
            p_ai=float(result["p_ai"]),
            p_tamper=None,
            signals={
                "tfidf_prob": float(probabilities["tfidf_prob"]),
                "statistical_prob": float(probabilities["statistical_prob"]),
                "combined_prob": float(probabilities["combined_prob"]),
            },
            evidence={
                "model": self.bundle.get("version"),
                "selected_method": self.bundle.get("selected_method"),
                "artifacts": artifacts,
                "gpt2_mean_nll": float(gpt2[0]),
                "gpt2_std_nll": float(gpt2[1]),
                "n_tokens": int(n_tokens),
            },
            text_clues=clues,
            quality_warnings=(
                list(sample.quality.warnings)
                + ([f"文本仅 {n_tokens} 个 GPT-2 token，长度效应明显"]
                   if n_tokens < 150 else [])
            ),
            notes=["P2 真实检测器：TF-IDF + 风格统计 + GPT-2 困惑度"],
            quality_flags=quality_flags,
        )
