"""Smoke tests proving the M0 scaffolding works end-to-end."""
import random

import numpy as np
import pytest
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

from opendetectrl import (
    BaseDetector,
    DetectionResult,
    list_detectors,
    load_detector,
    register_detector,
)
from opendetectrl.evaluation import (
    Evaluator,
    calibrate_threshold,
    compute_metrics,
    split_texts_labels,
)


@register_detector("toy_length")
class ToyLengthDetector(BaseDetector):
    """Toy detector: longer text -> higher score."""

    def score(self, texts):
        return np.array([len(t) for t in texts], dtype=float)


def test_core_import_and_diagnostic_runner_without_optional_dependencies(tmp_path):
    import os
    import subprocess
    import sys
    code = '''
import importlib.abc
import sys
class MissingOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'yaml', 'fastapi', 'matplotlib'}:
            raise ModuleNotFoundError('optional dependency absent', name=fullname.split('.')[0])
sys.meta_path.insert(0, MissingOptional())
from opendetectrl import BaseDetector, SourceModel
from opendetectrl.core import HFSourceModel
from opendetectrl.datasets import DatasetSample
from opendetectrl.experiments import ExperimentSpec, ExperimentRunner
try:
    HFSourceModel()
except ImportError as error:
    assert 'PyTorch' in str(error)
else:
    raise AssertionError('HFSourceModel must require torch')
spec = ExperimentSpec(output_dir=sys.argv[1], detectors=[{'name': 'diagnostic_length'}])
rows = [DatasetSample('short', 0), DatasetSample('long generated artificial sentence', 1)]
report = ExperimentRunner(spec, isolated=False).run({'train': rows, 'test': rows})
assert report['results']['diagnostic_length']['overall']['roc_auc'] == 1
print('minimal core passed')
'''
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=dict(os.environ),
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "minimal core passed" in result.stdout


def test_registry_and_predict():
    assert "toy_length" in list_detectors()
    det = load_detector("toy_length", threshold=5.0)
    results = det.predict(["hi", "this is a much longer sentence"])
    assert all(isinstance(r, DetectionResult) for r in results)
    assert results[0].label == "human"
    assert results[1].label == "ai"


def test_compute_metrics():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.3, 0.8, 0.9])
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["f1"] == 1.0


def test_compute_metrics_tpr_f1_at_fpr():
    """TPR@FPR and F1@FPR should be present and correct for separable data."""
    # 10 human (scores 0.01-0.10) + 10 AI (scores 0.91-1.00)
    scores = np.concatenate([np.arange(1, 11) / 100, np.arange(91, 101) / 100])
    labels = np.array([0] * 10 + [1] * 10)
    train_scores = np.array([0.1, 0.2, 0.7, 0.8])
    fpr_t = calibrate_threshold(train_scores, [0, 0, 1, 1], method="fpr_0.01")
    m = compute_metrics(labels, scores, threshold=0.5, target_fpr=0.01,
                        fpr_threshold=fpr_t)
    # Keys should exist
    assert "tpr_at_fpr_0.01" in m
    assert "f1_at_fpr_0.01" in m
    # With perfectly separable data, TPR@FPR=0.01 should be high
    assert m["tpr_at_fpr_0.01"] >= 0.5
    assert m["f1_at_fpr_0.01"] > 0.0


def test_compute_metrics_custom_fpr():
    """target_fpr parameter should produce correct metric keys."""
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1])
    fpr_t = calibrate_threshold([0.1, 0.2, 0.7, 0.8], [0, 0, 1, 1], method="fpr_0.05")
    m = compute_metrics(labels, scores, target_fpr=0.05, fpr_threshold=fpr_t)
    assert "tpr_at_fpr_0.05" in m
    assert "f1_at_fpr_0.05" in m


# ---------------------------------------------------------------------------
# Threshold calibration tests
# ---------------------------------------------------------------------------

def test_calibrate_threshold_youden():
    """Youden's J should pick the threshold that perfectly separates."""
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1])
    t = calibrate_threshold(scores, labels, method="youden")
    assert 0.3 <= t <= 0.7  # between or at the class boundary


def test_calibrate_threshold_f1():
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1])
    t = calibrate_threshold(scores, labels, method="f1")
    assert 0.3 <= t <= 0.7


def test_calibrate_threshold_eer():
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1])
    t = calibrate_threshold(scores, labels, method="eer")
    assert 0.3 <= t <= 0.7


@pytest.mark.parametrize("method", ["youden", "f1", "eer", "fpr_0.1"])
def test_calibrate_threshold_single_class(method):
    """过滤后缺少任一类别时不能宣称已完成二分类阈值校准。"""
    with pytest.raises(ValueError, match="两类"):
        calibrate_threshold([0.1, 0.2, np.nan], [0, 0, 1], method=method)


def test_split_texts_labels():
    """Split should respect stratification and sizes."""
    texts = [f"text_{i}" for i in range(100)]
    labels = [0] * 50 + [1] * 50
    (tr_t, tr_l), (te_t, te_l) = split_texts_labels(
        texts, labels, test_size=0.5, random_state=42
    )
    assert len(tr_t) == 50
    assert len(te_t) == 50
    assert sum(tr_l) == 25  # stratified
    assert sum(te_l) == 25


# ---------------------------------------------------------------------------
# Evaluator three-mode tests
# ---------------------------------------------------------------------------

def test_evaluate_mode1_train_only():
    """Mode 1: only train — calibrate threshold, return (threshold, metrics)."""
    detector = load_detector("toy_length")
    texts = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"]
    labels = [0, 0, 0, 1, 1, 1]
    evaluator = Evaluator()
    threshold, metrics = evaluator.evaluate(
        detector, train_texts=texts, train_labels=labels, method="youden"
    )
    assert isinstance(threshold, float)
    assert "accuracy" in metrics
    assert "roc_auc" in metrics
    # The calibrated threshold should separate the two classes
    assert 3.0 <= threshold <= 4.0  # len("ccc")=3, len("dddd")=4


def test_evaluate_mode2_test_only():
    """Mode 2: only test — fixed threshold, return metrics."""
    detector = load_detector("toy_length")
    texts = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"]
    labels = [0, 0, 0, 1, 1, 1]
    evaluator = Evaluator()
    metrics = evaluator.evaluate(
        detector, test_texts=texts, test_labels=labels, threshold=3.5
    )
    assert isinstance(metrics, dict)
    assert metrics["accuracy"] == 1.0  # threshold 3.5 perfectly separates


def test_evaluate_mode3_train_test():
    """Mode 3: both — calibrate on train, evaluate on test."""
    detector = load_detector("toy_length")
    texts = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff"]
    labels = [0, 0, 0, 1, 1, 1]
    (tr_t, tr_l), (te_t, te_l) = split_texts_labels(
        texts, labels, test_size=0.5, random_state=42
    )
    evaluator = Evaluator()
    threshold, metrics = evaluator.evaluate(
        detector,
        train_texts=tr_t, train_labels=tr_l,
        test_texts=te_t, test_labels=te_l,
        method="youden",
    )
    assert isinstance(threshold, float)
    assert "accuracy" in metrics
    assert "roc_auc" in metrics


def test_evaluate_no_data_raises():
    """No train or test data should raise ValueError."""
    detector = load_detector("toy_length")
    evaluator = Evaluator()
    try:
        evaluator.evaluate(detector)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# DetectionResult confidence tests
# ---------------------------------------------------------------------------

def test_confidence_exactly_at_threshold_is_coin_flip():
    det = load_detector("toy_length", threshold=5.0)
    assert det.confidence_from_score(5.0) == 0.5  # sigmoid(0) is exactly 0.5


def test_confidence_grows_with_distance_from_threshold():
    det = load_detector("toy_length", threshold=5.0)
    on_boundary = det.confidence_from_score(5.0)
    slightly_off = det.confidence_from_score(6.0)
    farther = det.confidence_from_score(10.0)
    far_below = det.confidence_from_score(-5.0)
    assert on_boundary == 0.5
    assert on_boundary < slightly_off < farther
    assert far_below > slightly_off
    assert farther < 1.0  # asymptotic, never reaches 1


def test_predict_populates_confidence():
    det = load_detector("toy_length", threshold=5.0)
    results = det.predict(["hi", "this is a much longer sentence"])
    assert results[0].confidence == det.confidence_from_score(results[0].score)
    assert results[0].confidence > 0.5  # score 2 is clearly below threshold 5
    assert results[1].confidence >= 0.5


@pytest.mark.parametrize("method", ["youden", "f1", "eer", "fpr_0.1"])
def test_calibration_filters_invalid_and_uses_strict_threshold(method):
    scores = [0.1, np.nan, 0.3, 0.7, np.inf, 0.9]
    labels = [0, 1, 0, 1, 0, 1]
    t = calibrate_threshold(scores, labels, method=method)
    assert t == calibrate_threshold([0.1, 0.3, 0.7, 0.9], [0, 0, 1, 1], method=method)
    assert compute_metrics(labels, scores, threshold=t)["accuracy"] == 1.0


def test_metrics_filters_scores_and_labels_together():
    m = compute_metrics([1, 0, 0, 1, 1, 0], [np.nan, 0.1, np.inf, 0.9, -np.inf, 0.2])
    assert m["accuracy"] == m["roc_auc"] == 1.0
    assert (m["n_input"], m["n_valid"], m["n_nan"], m["n_inf"], m["n_filtered"]) == (6, 3, 1, 2, 3)


@pytest.mark.parametrize("scores, labels", [
    ([np.nan, np.inf], [0, 1]), ([], []), ([0.1], [0, 1]),
])
def test_invalid_evaluation_data_raises(scores, labels):
    with pytest.raises(ValueError):
        calibrate_threshold(scores, labels)
    with pytest.raises(ValueError):
        compute_metrics(labels, scores)


def test_fixed_fpr_does_not_recalibrate_on_test():
    t = calibrate_threshold([0.1, 0.2, 0.7, 0.8], [0, 0, 1, 1], method="fpr_0.01")
    m = compute_metrics([0, 0, 1, 1], [0.8, 0.9, 1.0, 1.1], fpr_threshold=t)
    assert m["actual_fpr_at_target_0.01"] == 1.0
    assert m["f1_at_fpr_0.01"] == pytest.approx(2 / 3)
    assert "tpr_at_fpr_0.01" not in compute_metrics([0, 1], [0.1, 0.9])


def test_evaluator_updates_detector_threshold_and_train_fpr():
    det = ToyLengthDetector()
    ev = Evaluator()
    t, metrics = ev.evaluate(det, train_texts=["a", "bb", "ccc", "dddd"],
                             train_labels=[0, 0, 1, 1],
                             test_texts=["xxxxx", "yyyyyy", "zzzzzzz", "wwwwwwww"],
                             test_labels=[0, 0, 1, 1])
    assert det.threshold == t
    assert metrics["actual_fpr_at_target_0.01"] == 1.0
    assert metrics["fpr_threshold"] == ev.fpr_threshold


class RandomDetector(BaseDetector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.batches = []

    def score(self, texts):
        self.batches.append(list(texts))
        return np.array([random.random() + np.random.random() +
                         (torch.rand(()).item() if torch is not None else 0.0)
                         for _ in texts])


def test_unified_defaults_batches_seed_and_empty_input():
    det = RandomDetector(batch_size=2)
    assert (det.seed, det.max_attempts) == (0, 10)
    assert ToyLengthDetector().batch_size == 32
    texts = ["a", "b", "c", "d", "e"]
    first = det.score(texts)
    assert det.batches == [["a", "b"], ["c", "d"], ["e"]]
    assert np.array_equal(first, det.score(texts))
    assert np.array_equal(first, RandomDetector(batch_size=5).score(texts))
    assert not np.array_equal(first, RandomDetector(seed=1).score(texts))
    assert det.score([]).shape == (0,)
    assert ToyLengthDetector().score("abc").tolist() == [3.0]


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"batch_size": -1}, {"max_attempts": -1}])
def test_invalid_runtime_parameters(kwargs):
    with pytest.raises(ValueError):
        ToyLengthDetector(**kwargs)


def test_nonfinite_predictions_are_not_labeled_human():
    class InvalidDetector(BaseDetector):
        def score(self, texts):
            return np.full(len(texts), np.nan)

    result = InvalidDetector().predict(["invalid"])[0]
    assert result.label == "unknown"
    assert result.confidence == 0.0 and result.metadata["invalid_score"]


@pytest.mark.parametrize("method", ["fpr_bad", "fpr_nan", "fpr_-1", "fpr_1.1"])
def test_invalid_fpr_method_is_validated_before_class_check(method):
    with pytest.raises(ValueError, match="FPR"):
        calibrate_threshold([0.1, 0.2], [0, 0], method=method)


def test_metrics_single_class_has_undefined_ranking_metrics():
    m = compute_metrics([0, 1, 1], [np.nan, 0.7, 0.8], fpr_threshold=0.5)
    assert m["n_valid"] == 2 and m["n_filtered"] == 1
    assert m["accuracy"] == 1.0
    assert np.isnan(m["roc_auc"]) and np.isnan(m["avg_precision"])
    assert np.isnan(m["actual_fpr_at_target_0.01"])


class NumericDetector(BaseDetector):
    def score(self, texts):
        return np.array([float(text) for text in texts])


@pytest.mark.parametrize("case", ["single_class", "constant", "all_invalid"])
def test_example_reports_handle_filtered_and_constant_scores(monkeypatch, capsys, case):
    from types import SimpleNamespace
    from examples.detectors import _common
    from examples import evaluate_detectrl_x as example
    from opendetectrl.datasets.base import DatasetSample

    train = [DatasetSample(text=t, label=l) for t, l in
             [("0.1", 0), ("0.2", 0), ("0.8", 1), ("0.9", 1), ("nan", 1)]]
    cases = {
        "single_class": [("nan", 0), ("0.6", 1), ("0.7", 1)],
        "constant": [("0.5", 0), ("0.5", 1)],
        "all_invalid": [("nan", 0), ("inf", 1)],
    }
    test = [DatasetSample(text=t, label=l) for t, l in cases[case]]
    detector = NumericDetector(batch_size=2)
    monkeypatch.setattr(_common, "_save_result", lambda result: "unused.json")
    monkeypatch.setattr(example, "load_detector", lambda name, **kwargs: detector)
    if case == "all_invalid":
        with pytest.raises(ValueError, match="没有可评估"):
            _common.evaluate_and_report("numeric", detector, train, test)
        with pytest.raises(ValueError, match="没有可评估"):
            example.run_detector("numeric", {}, train, test)
        return

    result = _common.evaluate_and_report("numeric", detector, train, test)
    overall = result["metrics"]["youden"]
    assert result["n_train_filtered"] == 1
    assert overall["fpr_threshold"] == calibrate_threshold(
        [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], method="fpr_0.01")
    other = example.run_detector("numeric", {}, train, test)
    other["status"] = "pass"
    args = SimpleNamespace(languages=None, n_per_group=None, max_train=5, max_test=3)
    report = example.render_markdown({"numeric": other}, "synthetic", args)
    if case == "single_class":
        assert np.isnan(overall["roc_auc"])
        assert "N/A" in capsys.readouterr().out and "N/A" in report
        assert len(result["examples"]) == 1
    else:
        assert overall["roc_auc"] == 0.5 and result["constant_scores"]


def test_lightweight_detector_seed_does_not_require_torch(monkeypatch):
    import builtins
    from opendetectrl.core.base import seed_everything

    original_import = builtins.__import__

    def import_without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ModuleNotFoundError("torch 未安装")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_torch)
    seed_everything(3)
    values = (random.random(), np.random.random())
    seed_everything(3)
    assert values == (random.random(), np.random.random())
    detector = ToyLengthDetector(seed=3)
    assert detector.score(["abc"]).tolist() == [3.0]
    assert detector.predict(["abc"])[0].label == "ai"
