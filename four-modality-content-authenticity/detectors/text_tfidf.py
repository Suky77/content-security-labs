"""文本单模态 MVP：TF-IDF + 逻辑回归。

只复用已有的 ``text_model.joblib`` 中的 TF-IDF 向量化器和线性分类头：
    - 不加载 GPT-2、CLIP 等骨干；
    - 不读取或修改校准器；
    - 只提供辅助线索，不自动通过或拦截。

该头是在英文新闻语料上训练的。遇到以非拉丁文字为主的输入时必须弃权，
不能把域外输入的高分当作有效检测结果。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse

from core.errors import DetectorError
from core.input_adapter import decode_text
from core.schema import Modality, Sample, SignalSet

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "p2" / "text_model.joblib"
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _non_latin_is_dominant(text: str) -> bool:
    """判断非拉丁字符是否占主导，用于拦截明确的语言域外输入。

    这不是通用语言识别器，只覆盖当前最常见、且已有失败证据的情形：
    中文等非拉丁文本输入英文新闻分类器。返回 True 时只弃权，不尝试猜标签。
    """
    ascii_letters = sum(1 for char in text if char.isascii() and char.isalpha())
    non_ascii_letters = sum(
        1 for char in text if not char.isascii() and char.isalpha()
    )
    return non_ascii_letters >= 20 and non_ascii_letters > ascii_letters


def _top_contributions(
    word_matrix: sparse.spmatrix,
    char_matrix: sparse.spmatrix,
    coefficients: np.ndarray,
    word_names: np.ndarray,
    char_names: np.ndarray,
    limit: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """返回线性模型里对当前文本正、负贡献最大的 n-gram。

    contribution = TF-IDF 值 × 分类系数。它是模型解释，不是因果证据。
    """
    n_word = word_matrix.shape[1]
    word_coef = coefficients[:n_word]
    char_coef = coefficients[n_word:]
    candidates: list[tuple[str, str, float]] = []
    for kind, matrix, weights, names in (
        ("word", word_matrix, word_coef, word_names),
        ("char", char_matrix, char_coef, char_names),
    ):
        coo = matrix.tocoo()
        for index, value in zip(coo.col, coo.data):
            contribution = float(value) * float(weights[index])
            if contribution:
                candidates.append((kind, str(names[index]), contribution))

    positive = sorted(
        (item for item in candidates if item[2] > 0),
        key=lambda item: item[2],
        reverse=True,
    )[:limit]
    negative = sorted(
        (item for item in candidates if item[2] < 0),
        key=lambda item: item[2],
    )[:limit]

    def render(items: list[tuple[str, str, float]]) -> list[dict[str, Any]]:
        return [
            {"source": kind, "term": term, "contribution": round(score, 6)}
            for kind, term, score in items
        ]

    return {"toward_ai": render(positive), "toward_human": render(negative)}


class TextTFIDFDetector:
    """轻量文本检测器：只依赖 TF-IDF 特征和逻辑回归头。"""

    modality = Modality.TEXT
    name = "text.tfidf-lr"
    version = "0.1.0-text-mvp"

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.exists():
            raise DetectorError(
                f"找不到文本模型 {path}；当前文本 MVP 只依赖随包的 "
                "models/p2/text_model.joblib"
            )
        try:
            self.bundle = joblib.load(path)
            self.word_vectorizer = self.bundle["word_vectorizer"]
            self.char_vectorizer = self.bundle["char_vectorizer"]
            self.classifier = self.bundle["tfidf_clf"]
            self.word_names = self.word_vectorizer.get_feature_names_out()
            self.char_names = self.char_vectorizer.get_feature_names_out()
        except Exception as exc:
            raise DetectorError(
                f"文本 TF-IDF 模型加载失败：{type(exc).__name__}: {exc}"
            ) from exc

    def predict(self, sample: Sample) -> SignalSet:
        text, encoding, strict_ok = decode_text(sample.raw)
        if not text.strip():
            raise DetectorError(f"文本为空：{sample.path.name}")

        word_matrix = self.word_vectorizer.transform([text])
        char_matrix = self.char_vectorizer.transform([text])
        features = sparse.hstack([word_matrix, char_matrix], format="csr")
        try:
            probability = float(self.classifier.predict_proba(features)[0, 1])
            coefficients = np.asarray(self.classifier.coef_, dtype=float).reshape(-1)
            if coefficients.size != features.shape[1]:
                raise ValueError(
                    f"分类系数维度 {coefficients.size} 与特征维度 "
                    f"{features.shape[1]} 不一致"
                )
            contributions = _top_contributions(
                word_matrix, char_matrix, coefficients,
                self.word_names, self.char_names,
            )
        except Exception as exc:
            raise DetectorError(
                f"文本 TF-IDF 推理失败：{type(exc).__name__}: {exc}"
            ) from exc

        word_count = len(_WORD_RE.findall(text))
        non_latin_dominant = _non_latin_is_dominant(text)
        flags = {
            "text_non_latin_dominant": non_latin_dominant,
            "text_very_short": word_count < 50,
            "text_short": 50 <= word_count < 150,
            "advisory_only": True,
        }

        warnings = list(sample.quality.warnings)
        if non_latin_dominant:
            warnings.append(
                "文本以非拉丁字符为主；当前 TF-IDF 模型仅按英文新闻训练，"
                "已强制转人工复核"
            )
        elif word_count < 150:
            warnings.append(
                f"英文词数约 {word_count}（少于 150），TF-IDF 证据有限"
            )
        if not strict_ok:
            warnings.append("文本未通过严格解码，已含替换字符")

        clues = [
            f"文本 MVP（TF-IDF 逻辑回归）P(AI)={probability:.3f}",
            "仅使用英文词/字符 n-gram，不加载 GPT-2、CLIP 或其他骨干",
        ]
        if contributions["toward_ai"]:
            clues.append(
                "支持 AI 的 n-gram："
                + "、".join(
                    f"{item['term']}({item['contribution']:+.3f})"
                    for item in contributions["toward_ai"][:3]
                )
            )
        if contributions["toward_human"]:
            clues.append(
                "支持真实文本的 n-gram："
                + "、".join(
                    f"{item['term']}({item['contribution']:+.3f})"
                    for item in contributions["toward_human"][:3]
                )
            )
        clues.append("未做跨域概率校准；结果仅辅助人工复核，不自动通过或拦截")

        return SignalSet(
            detector=self.name,
            detector_version=self.version,
            p_ai=probability,
            p_tamper=None,
            signals={"tfidf_prob": probability},
            evidence={
                "model": "text-tfidf-lr",
                "model_bundle": self.bundle.get("version"),
                "selected_method": "tfidf",
                "training_domain": "英文新闻/说明类文本",
                "word_features": int(word_matrix.shape[1]),
                "char_features": int(char_matrix.shape[1]),
                "word_count_approx": word_count,
                "encoding": encoding,
                "contributions": contributions,
            },
            text_clues=clues,
            quality_warnings=warnings,
            notes=[
                "文本单模态 MVP：TF-IDF（词 1–2 gram + 字符 n-gram）+ 逻辑回归",
                "未加载 GPT-2/CLIP；无跨模态或外部专家分支",
                "域外、过短文本强制弃权；其余结果也只作为复核线索",
            ],
            quality_flags=flags,
        )
