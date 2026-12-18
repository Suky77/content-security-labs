"""文本特征：风格统计 + GPT-2 困惑度。

功能：
    - ``style_features``：句长、burstiness、词汇多样性、标点/大小写比例等；
    - ``GPT2Scorer``：用 GPT-2 计算 token 负对数似然、困惑度与高困惑度比例；
    - 同时返回 token 级 NLL，供报告生成“token 对数概率热图”。

原理：
    AI 文本常见“句长更均匀、词汇重复更少、困惑度更低、token 概率更平滑”；
    但这些信号会受长度、话题和模型影响。因此：
        - 主模型不使用原始字符数/词数，避免把“长度”当捷径；
        - 长度-only 基线单独评测，量化捷径强度；
        - GPT-2 特征按 token 归一化，降低长度影响。
    注意：困惑度依赖语言模型与文本领域，只能作为证据之一，不能单独下结论。

作用：
    为文本检测器提供可解释的统计与语言模型特征，并支持证据可视化。
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STYLE_NAMES = [
    "avg_word_len",
    "sent_len_mean",
    "sent_len_std",
    "burstiness",
    "type_token_ratio",
    "stopword_ratio",
    "comma_ratio",
    "period_ratio",
    "question_ratio",
    "exclaim_ratio",
    "digit_ratio",
    "upper_ratio",
    "newline_ratio",
    "punct_ratio",
]

GPT2_NAMES = [
    "gpt2_mean_nll",
    "gpt2_std_nll",
    "gpt2_log_ppl",
    "gpt2_p90_nll",
    "gpt2_high_nll_frac",
]


def _normalize_newlines(text: str) -> str:
    """统一换行符，避免 Windows CRLF 与 LF 造成 GPT-2 token 化差异。

    训练侧 ``read_text`` 会把 CRLF 转成 LF；运行时检测器直接读原始字节，
    因此必须在特征函数入口统一，保证训练/推理一致。
    """
    return (text or "").replace("\r\n", "\n").replace("\r", "\n")


def sentence_lengths(text: str) -> list[int]:
    """按句末标点/换行切句，返回每句词数（用于 burstiness 与证据图）。"""
    text = _normalize_newlines(text)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    lengths = []
    for sentence in sentences:
        words = re.findall(r"[A-Za-z']+", sentence)
        if words:
            lengths.append(len(words))
    return lengths


def style_features(text: str) -> np.ndarray:
    """计算与长度弱相关的风格特征。

    使用比例/均值/方差而不是原始字符数，尽量降低“文本越长越像某类”的捷径。
    """
    text = _normalize_newlines(text)
    words = re.findall(r"[A-Za-z']+", text)
    lower_words = [word.lower() for word in words]
    sentences = sentence_lengths(text)
    char_count = max(len(text), 1)
    word_count = max(len(words), 1)

    if sentences:
        sent_mean = float(np.mean(sentences))
        sent_std = float(np.std(sentences))
        burstiness = sent_std / (sent_mean + 1e-6)
    else:
        sent_mean = sent_std = burstiness = 0.0

    unique_ratio = len(set(lower_words)) / word_count
    stopword_ratio = sum(
        1 for word in lower_words if word in ENGLISH_STOP_WORDS
    ) / word_count

    features = [
        float(np.mean([len(word) for word in words])) if words else 0.0,
        sent_mean,
        sent_std,
        burstiness,
        unique_ratio,
        stopword_ratio,
        text.count(",") / char_count,
        text.count(".") / char_count,
        text.count("?") / char_count,
        text.count("!") / char_count,
        sum(char.isdigit() for char in text) / char_count,
        sum(char.isupper() for char in text) / char_count,
        text.count("\n") / char_count,
        sum(1 for char in text if not char.isalnum() and not char.isspace()) / char_count,
    ]
    return np.asarray(features, dtype=np.float32)


class GPT2Scorer:
    """GPT-2 困惑度/ token NLL 计算器。

    计算方式：
        - 文本 token 化后按 1024 token 窗口、512 步长切块（最多 4 块）；
        - 对每个 token 计算 ``-log P(token | 前文)``；
        - 汇总均值、标准差、90 分位、高 NLL 比例与困惑度。

    证据：
        ``score()`` 同时返回 token 字符串与前若干个 NLL，供 token 热图使用。
    """

    def __init__(self, model_name: str = "gpt2", device=None) -> None:
        import torch
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast

        self.torch = torch
        self.device = device or (torch.device("cuda") if torch.cuda.is_available()
                                 else torch.device("cpu"))
        self.tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def score(self, text: str, max_tokens: int = 1024, max_chunks: int = 4) -> dict[str, Any]:
        """返回特征字典与 token 级 NLL。"""
        text = _normalize_newlines(text)
        token_ids = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0]
        if token_ids.numel() == 0:
            return {
                "features": np.zeros(len(GPT2_NAMES), dtype=np.float32),
                "tokens": [],
                "nlls": [],
                "chunks": 0,
            }

        all_nlls: list[np.ndarray] = []
        all_tokens: list[str] = []
        stride = max_tokens // 2
        starts = list(range(0, max(token_ids.numel() - 1, 1), stride))[:max_chunks]
        with self.torch.inference_mode():
            for start in starts:
                chunk = token_ids[start:start + max_tokens]
                if chunk.numel() < 2:
                    continue
                chunk = chunk.unsqueeze(0).to(self.device)
                logits = self.model(chunk).logits[0]
                # 位置 i 的 logits 预测 token i+1
                log_probs = self.torch.log_softmax(logits[:-1], dim=-1)
                targets = chunk[0, 1:]
                nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1).cpu().numpy()
                all_nlls.append(nll)
                all_tokens.extend(
                    self.tokenizer.convert_ids_to_tokens(chunk[0, 1:].cpu().tolist())
                )

        if not all_nlls:
            return {
                "features": np.zeros(len(GPT2_NAMES), dtype=np.float32),
                "tokens": [],
                "nlls": [],
                "chunks": 0,
            }

        nll_values = np.concatenate(all_nlls).astype(np.float32)
        mean_nll = float(nll_values.mean())
        features = np.asarray([
            mean_nll,
            float(nll_values.std()),
            float(math.log(math.exp(min(mean_nll, 20.0)))),
            float(np.percentile(nll_values, 90)),
            float(np.mean(nll_values > 5.0)),
        ], dtype=np.float32)
        return {
            "features": features,
            "tokens": all_tokens[:300],
            "nlls": nll_values[:300].tolist(),
            "chunks": len(all_nlls),
        }
