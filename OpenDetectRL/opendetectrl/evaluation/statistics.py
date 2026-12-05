"""固定协议统计、概率质量与成对置信区间。"""

import numpy as np
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from .evaluator import _filter_finite_scores, compute_metrics


def ranking_curves(labels, scores):
    labels, scores, counts = _filter_finite_scores(labels, scores)
    if len(np.unique(labels)) < 2:
        return {**counts, "roc": None, "pr": None, "pr_auc_trapezoid": None}
    fpr, tpr, thresholds = roc_curve(labels, scores)
    precision, recall, pr_thresholds = precision_recall_curve(labels, scores)
    return {
        **counts,
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thresholds.tolist()},
        "pr": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": pr_thresholds.tolist(),
        },
        "pr_auc_trapezoid": float(auc(recall, precision)),
    }


def probability_metrics(labels, probabilities, bins=10):
    if type(bins) is not int or bins < 1:
        raise ValueError("bins 必须为正整数")
    labels, probabilities, counts = _filter_finite_scores(labels, probabilities)
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("概率必须在 [0,1]，不能用任意 confidence 代替 p_ai")
    records, ece = [], 0.0
    for i in range(bins):
        lower, upper = i / bins, (i + 1) / bins
        selected = (probabilities >= lower) & (
            probabilities <= upper if i == bins - 1 else probabilities < upper
        )
        n = int(selected.sum())
        confidence = float(probabilities[selected].mean()) if n else None
        frequency = float(labels[selected].mean()) if n else None
        if n:
            ece += n / len(labels) * abs(confidence - frequency)
        records.append(
            {
                "lower": lower,
                "upper": upper,
                "n": n,
                "mean_probability": confidence,
                "ai_frequency": frequency,
            }
        )
    order = np.argsort(-np.maximum(probabilities, 1 - probabilities), kind="stable")
    errors = ((probabilities[order] >= 0.5).astype(int) != labels[order]).astype(float)
    denominator = np.arange(1, len(labels) + 1)
    return {
        **counts,
        "ece": float(ece),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "reliability": records,
        "risk_coverage": {
            "coverage": (denominator / len(labels)).tolist(),
            "risk": (errors.cumsum() / denominator).tolist(),
        },
        "calculation_coverage": len(labels) / counts["n_input"],
    }


def binary_report(labels, scores, threshold, fpr_thresholds=None, probabilities=None):
    result = compute_metrics(labels, scores, threshold=threshold)
    y, s, counts = _filter_finite_scores(labels, scores)
    result["confusion_matrix"] = confusion_matrix(y, s > threshold, labels=[0, 1]).tolist()
    result["calculation_coverage"] = counts["n_valid"] / counts["n_input"]
    result["curves"] = ranking_curves(labels, scores)
    result["operating_points"] = {
        str(target): compute_metrics(
            labels, scores, threshold=threshold, target_fpr=float(target), fpr_threshold=value
        )
        for target, value in (fpr_thresholds or {}).items()
    }
    if probabilities is not None:
        result["probability"] = probability_metrics(labels, probabilities)
    return result


def _resample(labels, rng, mode, groups):
    if mode == "iid":
        return rng.choice(len(labels), len(labels), replace=True)
    if mode == "stratified":
        classes = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        return np.concatenate([rng.choice(c, len(c), replace=True) for c in classes])
    if mode != "group" or groups is None:
        raise ValueError("group bootstrap 需要明确的来源组")
    keys = np.unique(groups)
    if len(keys) < 2:
        raise ValueError("group bootstrap 至少需要两个独立来源组")
    return np.concatenate(
        [np.flatnonzero(groups == key) for key in rng.choice(keys, len(keys), replace=True)]
    )


def bootstrap_auc(
    labels, scores, iterations=500, seed=0, mode="stratified", groups=None, other_scores=None
):
    """other_scores 指定时，使用相同样本索引计算 AUROC 差，而非独立重抽样。"""
    if type(iterations) is not int or iterations < 1:
        raise ValueError("bootstrap iterations 必须为正整数")
    y = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    _filter_finite_scores(y, scores)
    valid = np.isfinite(scores)
    other = None if other_scores is None else np.asarray(other_scores, dtype=float)
    if other is not None:
        if other.shape != scores.shape:
            raise ValueError("成对分数长度不一致")
        valid &= np.isfinite(other)
    if groups is not None:
        groups = np.asarray(groups, dtype=str)
        if groups.shape != y.shape:
            raise ValueError("来源组与标签长度不一致")
        groups = groups[valid]
    y, scores = y[valid], scores[valid]
    other = other[valid] if other is not None else None
    if len(np.unique(y)) < 2:
        raise ValueError("bootstrap 需要两类共同有效样本")
    rng = np.random.RandomState(seed)
    values = []
    for _ in range(iterations):
        idx = _resample(y, rng, mode, groups)
        if len(np.unique(y[idx])) < 2:
            continue
        value = roc_auc_score(y[idx], scores[idx])
        if other is not None:
            value -= roc_auc_score(y[idx], other[idx])
        values.append(float(value))
    if not values:
        raise ValueError("bootstrap 没有两类有效重复样本")
    estimate = roc_auc_score(y, scores)
    if other is not None:
        estimate -= roc_auc_score(y, other)
    return {
        "estimate": float(estimate),
        "lower": float(np.quantile(values, 0.025)),
        "upper": float(np.quantile(values, 0.975)),
        "n_valid": len(y),
        "n_filtered": int((~valid).sum()),
        "iterations": iterations,
        "n_replicates": len(values),
        "seed": seed,
        "mode": mode,
        "paired": other is not None,
    }
