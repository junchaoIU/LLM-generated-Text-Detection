"""Evaluation utilities and metrics."""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from ..core.config import DEFAULT_SEED


def _filter_finite_scores(labels, scores):
    """同步过滤分数和标签，保留非有限值统计；不改变 score 输出的对齐关系。"""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels 和 scores 必须是一维等长数组")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels 必须为 0（human）或 1（AI）")
    valid = np.isfinite(scores)
    counts = {
        "n_input": len(scores), "n_valid": int(valid.sum()),
        "n_nan": int(np.isnan(scores).sum()), "n_inf": int(np.isinf(scores).sum()),
        "n_filtered": int((~valid).sum()),
    }
    if not valid.any():
        raise ValueError("过滤非有限分数后没有可评估样本")
    return labels[valid], scores[valid], counts


def _strict_roc(labels, scores):
    """ROC 使用 >=；阈值下移一个浮点单位以匹配框架的 score > threshold。"""
    fpr, tpr, thresholds = roc_curve(labels, scores)
    finite = np.isfinite(thresholds)
    thresholds[finite] = np.nextafter(thresholds[finite], -np.inf)
    return fpr, tpr, thresholds


def split_texts_labels(
    texts: Sequence[str],
    labels: Sequence[int],
    test_size: float = 0.5,
    random_state: int = DEFAULT_SEED,
) -> Tuple[Tuple[List[str], List[int]], Tuple[List[str], List[int]]]:
    """Split texts and labels into train / test halves.

    Most detection benchmarks (CHEAT, HC3, M4, …) ship without an official
    train/test split.  For zero-shot detectors that need a calibration set,
    use this to carve a random 50 % (or any ratio) from the full data.

    Args:
        texts: Input texts.
        labels: Ground-truth labels (1 = AI, 0 = human).
        test_size: Fraction held out for evaluation (default 0.5).
        random_state: Reproducibility seed.

    Returns:
        ``(train_texts, train_labels), (test_texts, test_labels)``
    """
    tr_texts, te_texts, tr_labels, te_labels = train_test_split(
        list(texts),
        list(labels),
        test_size=test_size,
        random_state=random_state,
        stratify=labels if len(set(labels)) > 1 else None,
    )
    return (tr_texts, tr_labels), (te_texts, te_labels)


def calibrate_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    method: str = "youden",
) -> float:
    """Find the optimal decision threshold on a calibration set.

    Args:
        scores: Detector scores (higher = more likely AI).
        labels: Ground-truth labels (1 = AI, 0 = human).
        method: Threshold selection strategy.

            - ``"youden"``: maximize Youden's J = TPR - FPR (default).
            - ``"f1"``: maximize F1 score.
            - ``"eer"``: equal error rate — threshold where FPR ≈ FNR.
            - ``"fpr_X.X"``: fixed-FPR operating point — threshold at the
              ROC point whose FPR is closest to (but not exceeding) the
              target, e.g. ``"fpr_0.1"`` -> FPR <= 10%. Useful for
              recall-oriented scenarios.

    Returns:
        Optimal threshold (float).
    """
    labels, scores, _ = _filter_finite_scores(labels, scores)
    if method not in ("youden", "f1", "eer") and not method.startswith("fpr_"):
        raise ValueError(f"未知阈值校准方法：{method!r}")

    target = None
    if method.startswith("fpr_"):
        try:
            target = float(method.split("_", 1)[1])
        except ValueError:
            raise ValueError(
                f"Invalid FPR calibration method: {method!r} (expect 'fpr_X.X')"
            ) from None
        if not 0 <= target <= 1:
            raise ValueError("目标 FPR 必须在 [0, 1] 内")

    if len(np.unique(labels)) < 2:
        raise ValueError("过滤后校准集必须同时包含 human 和 AI 两类样本")

    if target is not None:
        fpr, tpr, thresholds = _strict_roc(labels, scores)
        idx = int(np.searchsorted(fpr, target, side="right") - 1)
        return float(thresholds[max(idx, 0)])

    if method == "eer":
        # Equal Error Rate: find threshold where FPR ≈ 1 - TPR (i.e. FPR ≈ FNR).
        fpr, tpr, thresholds = _strict_roc(labels, scores)
        fnr = 1.0 - tpr
        idx = int(np.argmin(np.abs(fpr - fnr)))
        return float(thresholds[idx])

    if method == "f1":
        # Sweep over unique score values to maximize F1.
        candidates = np.nextafter(np.unique(scores), -np.inf)
        # Limit to at most 5000 candidate thresholds for efficiency.
        if len(candidates) > 5000:
            candidates = np.nextafter(
                np.quantile(scores, np.linspace(0, 1, 5000)), -np.inf
            )
        best_t, best_f1 = 0.0, -1.0
        for t in candidates:
            preds = (scores > t).astype(int)
            f1 = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        return best_t

    # Default: Youden's J.
    fpr, tpr, thresholds = _strict_roc(labels, scores)
    j_scores = tpr - fpr
    idx = int(np.argmax(j_scores))
    return float(thresholds[idx])


def compute_metrics(
    labels,
    scores,
    threshold: float = 0.5,
    target_fpr: float = 0.01,
    fpr_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Compute standard binary-classification detection metrics.

    Args:
        labels: Ground-truth labels (1 = AI-generated, 0 = human).
        scores: Detector scores (higher = more likely AI-generated).
        threshold: Decision threshold applied to ``scores``.
        target_fpr: FPR level for ``tpr_at_fpr`` and ``f1_at_fpr`` metrics
            (default 0.01 = 1 %).
        fpr_threshold: 在 train 上校准的固定 FPR 阈值；未传入时不计算
            TPR@FPR/F1@FPR，也不在当前数据集上寻找阈值。
    """
    labels, scores, counts = _filter_finite_scores(labels, scores)
    if np.isnan(threshold) or (fpr_threshold is not None and np.isnan(fpr_threshold)):
        raise ValueError("阈值不能为 NaN")
    preds = (scores > threshold).astype(int)

    metrics = {
        **counts,
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        # 过滤后只剩单类时排序指标无定义，保持结果键稳定并标记为 NaN。
        "roc_auc": float("nan"),
        "avg_precision": float("nan"),
    }
    # Rank-based metrics require both classes to be present.
    if len(np.unique(labels)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(labels, scores))
        metrics["avg_precision"] = float(average_precision_score(labels, scores))

    # 仅接受 train 上取得的固定 FPR 阈值；绝不在当前（test）集另选阈值。
    if fpr_threshold is not None:
        preds_at_fpr = (scores > fpr_threshold).astype(int)
        metrics[f"tpr_at_fpr_{target_fpr}"] = float(
            recall_score(labels, preds_at_fpr, zero_division=0)
        )
        metrics[f"f1_at_fpr_{target_fpr}"] = float(
            f1_score(labels, preds_at_fpr, zero_division=0)
        )
        human = labels == 0
        metrics[f"actual_fpr_at_target_{target_fpr}"] = (
            float(preds_at_fpr[human].mean()) if human.any() else float("nan")
        )
        metrics["fpr_threshold"] = float(fpr_threshold)
    return metrics


class Evaluator:
    """Run a detector over texts and compute metrics, with three modes.

    **Mode 1 — Train-only (calibrate)**:
        Pass ``train_texts`` + ``train_labels`` + ``method``.
        Scores on train, finds optimal threshold, reports train metrics.
        Returns ``(threshold, metrics)``.

    **Mode 2 — Test-only (fixed threshold)**:
        Pass ``test_texts`` + ``test_labels`` + ``threshold``.
        Scores on test with the given threshold.
        Returns ``metrics``.

    **Mode 3 — Train + Test (calibrate then evaluate)**:
        Pass both train and test data + ``method``.
        Calibrates threshold on train, evaluates on test.
        Returns ``(threshold, metrics)``.

    Example::

        ev = Evaluator()

        # Mode 1: only train
        threshold, train_metrics = ev.evaluate(
            detector, train_texts=..., train_labels=..., method="youden",
        )

        # Mode 2: only test
        test_metrics = ev.evaluate(
            detector, test_texts=..., test_labels=..., threshold=0.5,
        )

        # Mode 3: both
        threshold, test_metrics = ev.evaluate(
            detector,
            train_texts=..., train_labels=...,
            test_texts=..., test_labels=...,
            method="youden",
        )
    """

    def __init__(self, threshold: float = 0.5, target_fpr: float = 0.01):
        self.threshold = threshold
        self.target_fpr = target_fpr
        self.fpr_threshold = None

    def evaluate(
        self,
        detector,
        train_texts: Optional[Sequence[str]] = None,
        train_labels=None,
        test_texts: Optional[Sequence[str]] = None,
        test_labels=None,
        threshold: Optional[float] = None,
        method: str = "youden",
    ):
        """Evaluate a detector in one of three modes.

        Args:
            detector: A :class:`BaseDetector` instance.
            train_texts, train_labels: Training data (for calibration).
            test_texts, test_labels: Test data (for evaluation).
            threshold: Manual threshold (Mode 2). If ``None`` in test-only
                mode, falls back to ``self.threshold``.
            method: Threshold selection strategy — ``"youden"`` (default),
                ``"f1"``, or ``"eer"`` (Modes 1 and 3).

        Returns:
            - Mode 1 (train-only): ``(threshold, train_metrics)``
            - Mode 2 (test-only): ``test_metrics``
            - Mode 3 (train+test): ``(threshold, test_metrics)``
        """
        has_train = train_texts is not None
        has_test = test_texts is not None

        if not has_train and not has_test:
            raise ValueError(
                "Must provide at least train_texts or test_texts."
            )

        # --- Mode 1: train-only ---
        if has_train and not has_test:
            scores = np.asarray(detector.score(train_texts), dtype=float)
            labels = np.asarray(train_labels, dtype=int)
            t = calibrate_threshold(scores, labels, method=method)
            self.threshold = detector.threshold = t
            self.fpr_threshold = calibrate_threshold(
                scores, labels, method=f"fpr_{self.target_fpr}"
            )
            metrics = compute_metrics(
                labels, scores, threshold=t, target_fpr=self.target_fpr,
                fpr_threshold=self.fpr_threshold,
            )
            return t, metrics

        # --- Mode 2: test-only ---
        if has_test and not has_train:
            t = threshold if threshold is not None else self.threshold
            scores = np.asarray(detector.score(test_texts), dtype=float)
            labels = np.asarray(test_labels, dtype=int)
            metrics = compute_metrics(
                labels, scores, threshold=t, target_fpr=self.target_fpr,
                fpr_threshold=self.fpr_threshold,
            )
            detector.threshold = t
            return metrics

        # --- Mode 3: train + test ---
        # Calibrate on train
        train_scores = np.asarray(detector.score(train_texts), dtype=float)
        train_labels_arr = np.asarray(train_labels, dtype=int)
        t = calibrate_threshold(train_scores, train_labels_arr, method=method)
        self.threshold = detector.threshold = t
        self.fpr_threshold = calibrate_threshold(
            train_scores, train_labels_arr, method=f"fpr_{self.target_fpr}"
        )

        # Evaluate on test
        test_scores = np.asarray(detector.score(test_texts), dtype=float)
        test_labels_arr = np.asarray(test_labels, dtype=int)
        metrics = compute_metrics(
            test_labels_arr, test_scores,
            threshold=t, target_fpr=self.target_fpr,
            fpr_threshold=self.fpr_threshold,
        )
        metrics["n_train_filtered"] = int((~np.isfinite(train_scores)).sum())
        return t, metrics
