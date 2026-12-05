"""Tests for the detector x attack robustness matrix evaluator.

The toy components used here:

- ``ToyLengthDetector`` scores by text length -> evadable by truncation;
- ``KeywordDetector`` scores by a content marker "secret" -> unaffected
  by length-only attacks;
- ``NoopAttack`` / ``TruncateAttack`` / ``BrokenAttacker``.
"""
import json

import numpy as np
import pytest

from opendetectrl import BaseDetector, RobustnessMatrix, evaluate_robustness
from opendetectrl.attacks.base import BaseAttacker
from opendetectrl.core.registry import register_attacker, register_detector
from opendetectrl.evaluation import BASELINE_KEY


@register_detector("rob_toy_len")
class ToyLengthDetector(BaseDetector):
    """Score = text length (longer = more likely AI)."""

    def score(self, texts):
        return np.array([len(t) for t in texts], dtype=float)


@register_detector("rob_stable")
class KeywordDetector(BaseDetector):
    """Score based on a content marker length attacks cannot remove."""

    def score(self, texts):
        return np.array([0.9 if "secret" in t.lower() else 0.1 for t in texts], dtype=float)


@register_detector("rob_broken")
class BrokenDetector(BaseDetector):
    """Fails on construction."""

    def __init__(self, **kwargs):
        raise RuntimeError("boom")

    def score(self, texts):
        return np.zeros(len(texts))


@register_attacker("rob_noop")
class NoopAttack(BaseAttacker):
    """Returns texts unchanged."""

    def attack(self, texts):
        return list(texts)


@register_attacker("rob_truncate")
class TruncateAttack(BaseAttacker):
    """Keeps the first 7 chars: 'secret' survives, length collapses."""

    def attack(self, texts):
        return [t[:7] for t in texts]


@register_attacker("rob_broken_attack")
class BrokenAttacker(BaseAttacker):
    """Raises during attack."""

    def attack(self, texts):
        raise RuntimeError("attack boom")


class CountingAttack(BaseAttacker):
    """Unregistered: passed by instance; counts invocations."""

    def __init__(self):
        self.calls = 0

    def attack(self, texts):
        self.calls += 1
        return list(texts)


def _make_data():
    """AI texts are long and contain 'secret'; human texts are short."""
    ai = [f"secret{'a' * (60 + i)}" for i in range(8)]  # len 66..73
    hu = [f"hum{'b' * i}" for i in range(5, 13)]  # len 8..15, no marker
    return ai + hu, [1] * len(ai) + [0] * len(hu)


LEN_KWARGS = {"rob_toy_len": {"threshold": 40.0}}


def _run(**overrides):
    texts, labels = _make_data()
    kwargs = dict(
        detectors=["rob_toy_len", "rob_stable"],
        attackers=["rob_noop", "rob_truncate"],
        test_texts=texts,
        test_labels=labels,
        detector_kwargs=LEN_KWARGS,
        verbose=False,
    )
    kwargs.update(overrides)
    return evaluate_robustness(**kwargs)


# ---------------------------------------------------------------------------
# Structure and exports
# ---------------------------------------------------------------------------

def test_top_level_exports():
    assert callable(evaluate_robustness)
    assert issubclass(RobustnessMatrix, object)
    assert BASELINE_KEY == "none"


def test_matrix_structure():
    matrix = _run()
    assert matrix.detectors == ["rob_toy_len", "rob_stable"]
    assert matrix.attacks == ["rob_noop", "rob_truncate"]
    assert set(matrix.results["rob_toy_len"]) == {BASELINE_KEY, "rob_noop", "rob_truncate"}
    base = matrix.baseline("rob_toy_len")
    assert base["status"] == "pass"
    assert base["roc_auc"] == 1.0  # perfectly separable baseline
    assert "avg_precision" in base and "f1" in base
    # target_fpr metric keys use the default level 0.01
    assert "tpr_at_fpr_0.01" in base


# ---------------------------------------------------------------------------
# ASR and AUROC drop semantics
# ---------------------------------------------------------------------------

def test_noop_attack_zero_asr_and_drop():
    matrix = _run()
    cell = matrix.results["rob_toy_len"]["rob_noop"]
    assert cell["asr"] == 0.0
    assert cell["auroc_drop"] == 0.0


def test_truncate_attack_defeats_length_detector():
    """Truncation collapses AI lengths below the decision threshold: full
    ASR and a large AUROC drop (scores now sit entirely below human scores)."""
    texts, labels = _make_data()
    matrix = evaluate_robustness(
        detectors=["rob_toy_len"],
        attackers=["rob_truncate"],
        test_texts=texts,
        test_labels=labels,
        threshold=40.0,  # decision threshold used when no train data
        verbose=False,
    )
    cell = matrix.results["rob_toy_len"]["rob_truncate"]
    assert cell["asr"] == 1.0
    assert cell["auroc_drop"] >= 0.9


def test_keyword_detector_survives_truncation():
    """'secret' survives 7-char truncation -> detection unchanged."""
    matrix = _run()
    cell = matrix.results["rob_stable"]["rob_truncate"]
    assert cell["asr"] == 0.0
    assert cell["auroc_drop"] == 0.0
    assert cell["roc_auc"] == 1.0


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------

def test_accessors():
    matrix = _run()
    assert matrix.mean_auroc_drop("rob_toy_len") == pytest.approx(0.5)  # (0 + 1) / 2
    assert matrix.mean_auroc_drop("rob_stable") == 0.0
    assert matrix.most_effective_attack("rob_toy_len")[0] == "rob_truncate"
    assert matrix.most_effective_attack("rob_toy_len")[1] >= 0.9
    assert matrix.baseline("missing") is None


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_on_error_continue_broken_components():
    matrix = evaluate_robustness(
        detectors=["rob_broken", "rob_toy_len"],
        attackers=["rob_broken_attack", "rob_noop"],
        test_texts=[*(f"secret{'a' * 60}" for _ in range(4))],
        test_labels=[1] * 4,
        detector_kwargs=LEN_KWARGS,
        verbose=False,
    )
    broken_row = matrix.results["rob_broken"]
    assert broken_row[BASELINE_KEY]["status"] == "fail"
    assert "RuntimeError" in broken_row[BASELINE_KEY]["error"]
    # healthy detector still evaluated; broken attack gets a fail column
    row = matrix.results["rob_toy_len"]
    assert row["rob_noop"]["status"] == "pass"
    assert row["rob_broken_attack"]["status"] == "fail"
    assert "attack boom" in row["rob_broken_attack"]["error"]


def test_on_error_raise_propagates():
    texts, labels = _make_data()
    with pytest.raises(RuntimeError):
        evaluate_robustness(
            detectors=["rob_broken"],
            attackers=[],
            test_texts=texts,
            test_labels=labels,
            on_error="raise",
            verbose=False,
        )


def test_unknown_detector_name_yields_fail_row():
    texts, labels = _make_data()
    matrix = evaluate_robustness(
        detectors=["rob_nope"],
        attackers=[],
        test_texts=texts,
        test_labels=labels,
        verbose=False,
    )
    cell = matrix.results["rob_nope"][BASELINE_KEY]
    assert cell["status"] == "fail"
    assert "KeyError" in cell["error"]


def test_invalid_entry_type_raises():
    texts, labels = _make_data()
    with pytest.raises(TypeError):
        evaluate_robustness(
            detectors=[123],
            attackers=[],
            test_texts=texts,
            test_labels=labels,
            verbose=False,
        )


def test_invalid_on_error_raises():
    texts, labels = _make_data()
    with pytest.raises(ValueError):
        evaluate_robustness(
            detectors=["rob_toy_len"],
            attackers=[],
            test_texts=texts,
            test_labels=labels,
            on_error="bad",
            verbose=False,
        )


# ---------------------------------------------------------------------------
# Input forms, calibration, sharing
# ---------------------------------------------------------------------------

def test_mapping_input():
    texts, labels = _make_data()
    matrix = evaluate_robustness(
        detectors={"len": ToyLengthDetector(threshold=40.0)},
        attackers={"nop": NoopAttack()},
        test_texts=texts,
        test_labels=labels,
        verbose=False,
    )
    assert matrix.detectors == ["len"]
    assert matrix.results["len"]["nop"]["status"] == "pass"


def test_calibration_fpr_method():
    texts, labels = _make_data()
    matrix = evaluate_robustness(
        detectors=["rob_toy_len"],
        attackers=["rob_noop"],
        test_texts=texts,
        test_labels=labels,
        train_texts=texts,
        train_labels=labels,
        detector_kwargs=LEN_KWARGS,
        calibrate_method="fpr_0.1",
        verbose=False,
    )
    assert matrix.calibrate_method == "fpr_0.1"
    thr = matrix.results["rob_toy_len"][BASELINE_KEY]["threshold"]
    assert thr >= 8  # human lengths 8..15 -> low-FPR threshold stays above them


def test_attacked_texts_shared_across_detectors():
    counting = CountingAttack()
    texts, labels = _make_data()
    evaluate_robustness(
        detectors=["rob_toy_len", "rob_stable"],
        attackers={"count": counting},
        test_texts=texts,
        test_labels=labels,
        detector_kwargs=LEN_KWARGS,
        verbose=False,
    )
    assert counting.calls == 1  # attacked once, not once per detector


def test_attack_human_too_smoke():
    texts, labels = _make_data()
    matrix = evaluate_robustness(
        detectors=["rob_toy_len"],
        attackers=["rob_truncate"],
        test_texts=texts,
        test_labels=labels,
        detector_kwargs=LEN_KWARGS,
        attack_human_too=True,
        verbose=False,
    )
    assert matrix.results["rob_toy_len"]["rob_truncate"]["status"] == "pass"


# ---------------------------------------------------------------------------
# Serialization / reporting
# ---------------------------------------------------------------------------

def test_to_dict_and_save(tmp_path):
    matrix = _run()
    d = matrix.to_dict()
    assert d["calibrate_method"] is None  # no train data -> fixed threshold
    assert d["baseline_key"] == "none"
    assert "rob_toy_len" in d["results"]

    path = str(tmp_path / "matrix.json")
    assert matrix.save(path) == path
    with open(path, encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["results"]["rob_toy_len"]["none"]["roc_auc"] == 1.0


def test_render_markdown():
    md = _run().render_markdown()
    assert "# Detector x Attack Robustness Matrix" in md
    assert "| Detector | none |" in md
    assert "rob_truncate" in md
    assert "(Δ" in md  # auroc drop annotations
    assert "ASR" in md


class MappedDetector(BaseDetector):
    def __init__(self, mapping, **kwargs):
        super().__init__(**kwargs)
        self.mapping = mapping

    def score(self, texts):
        return np.array([self.mapping[text] for text in texts], dtype=float)


class PrefixAttack(BaseAttacker):
    def attack(self, texts):
        return ["atk:" + text for text in texts]


def test_nonfinite_scores_use_paired_samples_for_asr_and_auroc_drop():
    mapping = {"h0": 0.1, "h1": 0.9, "a0": 0.8, "a1": 0.7,
               "atk:h0": 0.1, "atk:h1": np.nan, "atk:a0": 0.05, "atk:a1": np.inf}
    matrix = evaluate_robustness(
        detectors={"mapped": MappedDetector(mapping)}, attackers={"prefix": PrefixAttack()},
        test_texts=["h0", "h1", "a0", "a1"], test_labels=[0, 0, 1, 1],
        attack_human_too=True, verbose=False, on_error="raise",
    )
    base = matrix.baseline("mapped")
    cell = matrix.results["mapped"]["prefix"]
    assert base["roc_auc"] == 0.5
    assert (cell["n_valid"], cell["n_nan"], cell["n_inf"], cell["n_filtered"]) == (2, 1, 1, 2)
    assert cell["asr"] == 1.0 and cell["auroc_drop"] == 1.0
    assert cell["fpr_threshold"] is None  # 固定阈值模式不在 test 校准。


@pytest.mark.parametrize("invalid", [False, True])
def test_filtered_single_class_and_all_invalid_reports(invalid):
    mapping = {"human": np.nan, "ai": np.nan if invalid else 0.8}
    matrix = evaluate_robustness(
        detectors={"mapped": MappedDetector(mapping)}, attackers={"noop": NoopAttack()},
        test_texts=["human", "ai"], test_labels=[0, 1], verbose=True,
    )
    cell = matrix.results["mapped"]["noop"]
    assert cell["status"] == ("fail" if invalid else "pass")
    assert matrix.mean_auroc_drop("mapped") is None
    assert matrix.most_effective_attack("mapped") is None
    report = matrix.render_markdown()
    assert ("FAIL" if invalid else "N/A") in report
    if not invalid:
        assert np.isnan(cell["roc_auc"]) and "auroc_drop" not in cell


def test_report_handles_undefined_asr():
    matrix = _run(threshold=1000)
    assert matrix.results["rob_toy_len"]["rob_noop"]["asr"] is None
    assert "N/A" in matrix.render_markdown()


def test_robustness_fpr_thresholds_are_calibrated_once_on_train():
    from opendetectrl.evaluation import calibrate_threshold

    mapping = {"tr_h0": 0.1, "tr_h1": 0.2, "tr_a0": 0.7, "tr_a1": 0.8,
               "bad": np.nan, "te_h0": 0.8, "te_h1": 0.9, "te_a0": 1.0, "te_a1": 1.1}
    matrix = evaluate_robustness(
        detectors={"mapped": MappedDetector(mapping)}, attackers={"noop": NoopAttack()},
        train_texts=["tr_h0", "tr_h1", "tr_a0", "tr_a1", "bad"], train_labels=[0, 0, 1, 1, 0],
        test_texts=["te_h0", "te_h1", "te_a0", "te_a1"], test_labels=[0, 0, 1, 1],
        verbose=False, on_error="raise",
    )
    expected = calibrate_threshold([0.1, 0.2, 0.7, 0.8], [0, 0, 1, 1], method="fpr_0.01")
    for cell in matrix.results["mapped"].values():
        assert cell["fpr_threshold"] == expected and cell["n_train_filtered"] == 1
        assert cell["actual_fpr_at_target_0.01"] == 1.0


def test_single_class_calibration_records_failure_without_using_test():
    matrix = evaluate_robustness(
        detectors={"mapped": MappedDetector({"train": 0.1, "bad": np.nan})},
        attackers={"noop": NoopAttack()}, train_texts=["train", "bad"], train_labels=[0, 1],
        test_texts=["not_scored"], test_labels=[1], verbose=False,
    )
    assert matrix.baseline("mapped")["status"] == "fail"
    assert "两类" in matrix.baseline("mapped")["error"]
    assert matrix.results["mapped"]["noop"]["status"] == "fail"