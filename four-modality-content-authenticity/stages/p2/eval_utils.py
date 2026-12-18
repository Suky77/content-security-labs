"""P2 5 折评测与最终模型训练工具。

功能：
    - 文本：长度-only、TF-IDF、GPT-2/风格统计、TF-IDF+统计 四种方法的 5 折评测；
    - 图像：分辨率-only、格式-only、raw 取证、标准化取证、CLIP、混合 六种方法；
    - 用全部数据训练最终部署模型，保存预处理器与分类头。

原理：
    - 每个折内重新拟合 TF-IDF、标准化器和分类器，测试折不参与任何拟合，避免泄漏；
    - 文本主模型不使用原始长度，长度-only 基线单独量化捷径；
    - 图像主模型使用 256×256 JPEG Q90 标准化条件，分辨率/格式-only 基线单独量化捷径；
    - 分类器固定为逻辑回归，超参数固定，不做测试集调参；报告 5 折均值±标准差。

作用：
    产出可复现的实验数字与可部署模型；P3 在此基础上加入音频/视频、融合与校准。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stages.p2.common import SEED, fold_summary


def _classifier() -> LogisticRegression:
    """固定超参数的逻辑回归；balanced 处理类别不平衡。"""
    return LogisticRegression(
        C=1.0,
        max_iter=3000,
        class_weight="balanced",
        solver="liblinear",
        random_state=SEED,
    )


def _vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    """词级 + 字符级 TF-IDF；字符 n-gram 对风格/拼写更敏感。"""
    word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=20000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        max_features=30000,
        sublinear_tf=True,
    )
    return word, char


def _predict(clf, X) -> tuple[np.ndarray, np.ndarray]:
    prob = clf.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(np.int64)
    return pred, prob


def evaluate_text_methods(
    texts: list[str],
    char_counts: np.ndarray,
    style: np.ndarray,
    gpt2: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """对四种文本方法做同一套 5 折评测。

    Returns:
        {method: {"pred": ..., "prob": ..., "summary": ...}}
    """
    stats = np.hstack([style, gpt2])
    results: dict[str, dict[str, Any]] = {}
    methods = ["length_only", "tfidf", "style_gpt2", "combined"]

    for method in methods:
        pred = np.zeros_like(y)
        prob = np.zeros(len(y), dtype=np.float64)
        for fold in sorted(set(int(value) for value in folds)):
            train_idx = np.where(folds != fold)[0]
            test_idx = np.where(folds == fold)[0]
            train_text = [texts[index] for index in train_idx]
            test_text = [texts[index] for index in test_idx]

            if method == "length_only":
                scaler = StandardScaler()
                X_train = scaler.fit_transform(char_counts[train_idx].reshape(-1, 1))
                X_test = scaler.transform(char_counts[test_idx].reshape(-1, 1))
                clf = _classifier().fit(X_train, y[train_idx])
            elif method == "tfidf":
                word, char = _vectorizers()
                X_train = sparse.hstack([
                    word.fit_transform(train_text),
                    char.fit_transform(train_text),
                ]).tocsr()
                X_test = sparse.hstack([
                    word.transform(test_text),
                    char.transform(test_text),
                ]).tocsr()
                clf = _classifier().fit(X_train, y[train_idx])
            elif method == "style_gpt2":
                scaler = StandardScaler()
                X_train = scaler.fit_transform(stats[train_idx])
                X_test = scaler.transform(stats[test_idx])
                clf = _classifier().fit(X_train, y[train_idx])
            else:  # combined
                word, char = _vectorizers()
                X_text_train = sparse.hstack([
                    word.fit_transform(train_text),
                    char.fit_transform(train_text),
                ]).tocsr()
                X_text_test = sparse.hstack([
                    word.transform(test_text),
                    char.transform(test_text),
                ]).tocsr()
                scaler = StandardScaler().fit(stats[train_idx])
                X_train = sparse.hstack([
                    X_text_train,
                    sparse.csr_matrix(scaler.transform(stats[train_idx])),
                ]).tocsr()
                X_test = sparse.hstack([
                    X_text_test,
                    sparse.csr_matrix(scaler.transform(stats[test_idx])),
                ]).tocsr()
                clf = _classifier().fit(X_train, y[train_idx])

            pred[test_idx], prob[test_idx] = _predict(clf, X_test)

        results[method] = {
            "pred": pred,
            "prob": prob,
            "summary": fold_summary(y, pred, prob, folds),
        }
        print(
            f"  text/{method}: F1={results[method]['summary']['overall']['f1']:.3f}, "
            f"AUC={results[method]['summary']['overall'].get('auc')}"
        )
    return results


def train_final_text(
    texts: list[str],
    char_counts: np.ndarray,
    style: np.ndarray,
    gpt2: np.ndarray,
    y: np.ndarray,
    selected_method: str,
) -> dict[str, Any]:
    """在全部文本上训练部署模型，返回可 joblib 保存的字典。"""
    stats = np.hstack([style, gpt2])
    word, char = _vectorizers()
    X_text = sparse.hstack([
        word.fit_transform(texts),
        char.fit_transform(texts),
    ]).tocsr()
    stats_scaler = StandardScaler().fit(stats)
    X_stats = stats_scaler.transform(stats)

    tfidf_clf = _classifier().fit(X_text, y)
    stats_clf = _classifier().fit(X_stats, y)
    X_combined = sparse.hstack([X_text, sparse.csr_matrix(X_stats)]).tocsr()
    combined_clf = _classifier().fit(X_combined, y)

    return {
        "version": "p2-text-v1",
        "selected_method": selected_method,
        "word_vectorizer": word,
        "char_vectorizer": char,
        "stats_scaler": stats_scaler,
        "tfidf_clf": tfidf_clf,
        "stats_clf": stats_clf,
        "combined_clf": combined_clf,
        "style_names": None,
        "gpt2_names": None,
        "trained_on": len(texts),
        "seed": SEED,
    }


def evaluate_dense_methods(
    features: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """对图像各特征组做逻辑回归 5 折评测。"""
    results: dict[str, dict[str, Any]] = {}
    for method, X in features.items():
        pred = np.zeros_like(y)
        prob = np.zeros(len(y), dtype=np.float64)
        for fold in sorted(set(int(value) for value in folds)):
            train_idx = np.where(folds != fold)[0]
            test_idx = np.where(folds == fold)[0]
            scaler = StandardScaler().fit(X[train_idx])
            clf = _classifier().fit(scaler.transform(X[train_idx]), y[train_idx])
            pred[test_idx], prob[test_idx] = _predict(
                clf, scaler.transform(X[test_idx])
            )
        results[method] = {
            "pred": pred,
            "prob": prob,
            "summary": fold_summary(y, pred, prob, folds),
        }
        print(
            f"  image/{method}: F1={results[method]['summary']['overall']['f1']:.3f}, "
            f"AUC={results[method]['summary']['overall'].get('auc')}"
        )
    return results


def train_final_image(features: dict[str, np.ndarray], y: np.ndarray,
                      selected_method: str) -> dict[str, Any]:
    """训练图像部署模型：混合、取证、CLIP 三个逻辑回归。"""
    bundles: dict[str, Any] = {}
    for name in ("forensic_std", "clip_std", "hybrid_std"):
        scaler = StandardScaler().fit(features[name])
        clf = _classifier().fit(scaler.transform(features[name]), y)
        bundles[name] = {"scaler": scaler, "clf": clf}
    return {
        "version": "p2-image-v1",
        "selected_method": selected_method,
        "models": bundles,
        "forensic_names": None,
        "clip_model": "openai/clip-vit-base-patch32",
        "standard_size": 256,
        "jpeg_quality": 90,
        "trained_on": int(len(y)),
        "seed": SEED,
    }
