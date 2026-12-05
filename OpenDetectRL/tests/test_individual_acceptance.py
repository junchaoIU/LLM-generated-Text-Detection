"""逐项的小规模实现验收，不用于检测器效果排名。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from opendetectrl.core.specs import (
    ExperimentSpec,
    ModelSpec,
    ResourceSpec,
    TrainingSpec,
)
from opendetectrl.datasets.base import DatasetSample
from opendetectrl.experiments.artifacts import fingerprint, write_json
from opendetectrl.experiments.runner import ExperimentRunner
from test_deep_acceptance import tiny_model


def training_records():
    return {
        split: [
            DatasetSample(
                f"doc {split} {generator} {label} {i}",
                label,
                generator=generator,
                metadata={"source_id": f"{split}-{generator}-{i}"},
            )
            for i in range(2)
            for generator in ("g1", "g2")
            for label in (0, 1)
        ]
        for split in ("train", "validation", "calibration", "test")
    }


def evidence(name, value):
    root = os.environ.get("OPENDETECTRL_INDIVIDUAL_EVIDENCE")
    if root:
        write_json(Path(root) / (name + ".json"), dict(value, scientific_validation=False))


@pytest.mark.parametrize("task", ["train", "fewshot", "attribution", "incremental"])
def test_each_real_training_task(tmp_path, task):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from opendetectrl.core.resources import ResourceSession
    from opendetectrl.training.tasks import run_training_task

    path = tiny_model(tmp_path / "initial")
    labels = {"human": 0, "ai": 1}
    if task == "attribution":
        labels = {"human": 0, "g1": 1, "g2": 2}
        torch.manual_seed(0)
        transformers.BertForSequenceClassification(
            transformers.BertConfig(
                vocab_size=12,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                num_labels=3,
            )
        ).save_pretrained(path)
    spec = ExperimentSpec(
        task=task,
        output_dir=str(tmp_path / "runs"),
        batch_size=4,
        training=TrainingSpec(
            model=ModelSpec(str(path), device="cpu"),
            label2id=labels,
            epochs=1,
            batch_size=4,
            max_length=16,
        ),
        options={"shots": 2, "stages": [["g1"], ["g2"]]},
        resources=ResourceSpec(cpu_threads=1),
    )
    rows = training_records()
    before = fingerprint({k: [s.to_dict() for s in values] for k, values in rows.items()})
    runner = ExperimentRunner(spec, isolated=False)
    with ResourceSession(spec.resources):
        output = run_training_task(runner, rows)
    assert fingerprint({k: [s.to_dict() for s in values] for k, values in rows.items()}) == before
    if task == "incremental":
        result = output["incremental"]
        assert len(result["stages"]) == 2
        assert all(Path(s["model_path"]).is_dir() for s in result["stages"].values())
        assert all(
            s["evaluation"]["trained_classifier"]["status"] == "pass"
            for s in result["stages"].values()
        )
    else:
        result = output["training"]
        assert Path(result["model_path"]).is_dir()
        assert result["manifest"]["test_used_for_training"] is False
        if task == "attribution":
            assert len(result["test_metrics"]["confusion_matrix"]) == 3
        else:
            assert result["evaluation"]["trained_classifier"]["status"] == "pass"
    evidence(
        "task__" + task,
        {"status": "pass", "real_cpu_training": True, "input_splits_unchanged": True, "task": task},
    )


@pytest.mark.parametrize("kind", ["multifeature", "s5"])
def test_each_feature_training_and_reload(tmp_path, kind):
    from opendetectrl.experiments.tasks import fit_feature_model
    from opendetectrl.core.resources import ResourceSession
    from opendetectrl.adapters.native import load_native

    model = tiny_model(tmp_path / "causal", causal=True) if kind == "s5" else None
    spec = ExperimentSpec(
        task="train",
        output_dir=str(tmp_path / "runs"),
        training=TrainingSpec(model=ModelSpec(str(model), device="cpu") if model else None),
        options={"feature_kind": kind, "feature_detectors": [{"name": "diagnostic_length"}]},
        resources=ResourceSpec(cpu_threads=1),
    )
    rows = training_records()
    runner = ExperimentRunner(spec, isolated=False)
    with ResourceSession(spec.resources):
        fitted = fit_feature_model(runner, rows)["features"]
        artifact = json.loads(Path(fitted["artifact"]).read_text())
        assert artifact["fit_split"] == "train"
        detector = load_native(kind, {"artifact": fitted["artifact"]}, spec, spec.training.model)
        scores = detector.score([s.text for s in rows["test"]])
        assert scores.shape == (len(rows["test"]),) and np.isfinite(scores).all()
    evidence(
        "native__" + kind,
        {
            "status": "pass",
            "fit_split": "train",
            "artifact_reload": True,
            "score_shape": list(scores.shape),
            "official_scientific_equivalence": False,
        },
    )


def test_each_language_experts_and_irm(tmp_path):
    from opendetectrl.adapters.native import ImplicitRewardDetector, LanguageExperts
    from opendetectrl.core.model_manager import ModelManager
    from opendetectrl.core.resources import ResourceSession

    model_a = tiny_model(tmp_path / "a", causal=True)
    model_b = tiny_model(tmp_path / "b", causal=True)
    with ResourceSession(ResourceSpec(cpu_threads=1)):
        a = ModelManager().source(ModelSpec(str(model_a), device="cpu"))
        b = ModelManager().source(ModelSpec(str(model_b), device="cpu"))
        try:
            irm = ImplicitRewardDetector(a, b)
            texts = ["doc human machine", "machine human doc"]
            got = irm.score(texts)
            import torch

            expected = []
            with torch.inference_mode():
                for text in texts:
                    values = []
                    for source in (a, b):
                        encoded = source.tokenize(text)
                        logits = source.model(**encoded).logits[:, :-1]
                        values.append(
                            logits.log_softmax(-1)
                            .gather(-1, encoded.input_ids[:, 1:].unsqueeze(-1))
                            .sum()
                            .item()
                        )
                    expected.append(values[0] - values[1])
            np.testing.assert_allclose(got, expected, atol=1e-6)
            experts = LanguageExperts({"en": irm})
            samples = [
                DatasetSample(texts[0], 1, language="en"),
                DatasetSample(texts[1], 1, language="missing"),
            ]
            routed = experts.score_records(samples)
            assert routed[0] == pytest.approx(got[0]) and np.isnan(routed[1])
        finally:
            ModelManager.unload(a)
            ModelManager.unload(b)
    evidence(
        "native__irm",
        {
            "status": "pass",
            "nonidentical_models": True,
            "direct_log_ratio_equal": True,
            "official_scientific_equivalence": False,
        },
    )
    evidence(
        "native__language_moe",
        {
            "status": "pass",
            "explicit_route_equal": True,
            "unknown_language_is_nan": True,
            "official_scientific_equivalence": False,
        },
    )


@pytest.mark.parametrize("task", ["train", "fewshot"])
def test_real_adversarial_task_variants(tmp_path, task):
    pytest.importorskip("accelerate")
    from opendetectrl.core.resources import ResourceSession
    from opendetectrl.core.specs import ComponentSpec
    from opendetectrl.training.tasks import run_training_task

    path = tiny_model(tmp_path / "initial")
    spec = ExperimentSpec(
        task=task,
        output_dir=str(tmp_path / "runs"),
        batch_size=4,
        training=TrainingSpec(
            model=ModelSpec(str(path), device="cpu"),
            batch_size=4,
            max_length=16,
            adversarial={"enabled": True},
        ),
        attackers=[ComponentSpec("format_noise", {"ratio": 1})],
        options={"shots": 2},
        resources=ResourceSpec(cpu_threads=1),
    )
    with ResourceSession(spec.resources):
        result = run_training_task(ExperimentRunner(spec, isolated=False), training_records())[
            "training"
        ]
    assert result["adversarial_training"]["rounds"]
    assert result["evaluation"]["trained_classifier"]["attacks"]["format_noise"]["status"] == "pass"
    evidence(
        "adversarial__" + task,
        {"status": "pass", "real_cpu_training": True, "protected_splits": True, "task": task},
    )


def test_real_target_feedback_training_loop(tmp_path):
    if os.environ.get("OPENDETECTRL_BACKEND_TESTS") != "1":
        pytest.skip("真实 TextAttack 反馈训练需显式启用外部后端")
    pytest.importorskip("accelerate")
    from opendetectrl.core.resources import ResourceSession
    from opendetectrl.core.specs import ComponentSpec
    from opendetectrl.training.tasks import run_training_task

    path = tiny_model(tmp_path / "initial")
    spec = ExperimentSpec(
        task="train",
        output_dir=str(tmp_path / "runs"),
        batch_size=4,
        training=TrainingSpec(
            model=ModelSpec(str(path), device="cpu"),
            batch_size=4,
            max_length=16,
            adversarial={"enabled": True},
        ),
        attackers=[
            ComponentSpec(
                "textattack",
                {"recipe": "DeepWordBugGao2018", "query_budget": 7, "max_percent": 0.5},
            )
        ],
        resources=ResourceSpec(cpu_threads=1),
    )
    with ResourceSession(spec.resources):
        result = run_training_task(ExperimentRunner(spec, isolated=False), training_records())[
            "training"
        ]
    assert result["adversarial_training"]["rounds"][0]["target_checkpoint"].endswith(
        "warmup/detector"
    )
    assert result["evaluation"]["trained_classifier"]["attacks"]["textattack"]["status"] == "pass"
    evidence(
        "adversarial__target_feedback",
        {
            "status": "pass",
            "real_textattack": True,
            "warmup_checkpoint_feedback": True,
            "clean_calibration_and_test_protected": True,
        },
    )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "role",
    [
        "score_model",
        "observer",
        "performer",
        "reference_model",
        "scoring_model",
        "sampling_model",
        "instruct_model",
        "base_model",
        "observer_model",
        "performer_model",
        "tokenizer",
        "tokenizer_name",
        "tokenizer_path",
        "small_model",
        "large_model",
    ],
)
def test_external_model_roles_participate_in_cache_identity(tmp_path, role, nested):
    from opendetectrl.core.specs import ComponentSpec
    from opendetectrl.experiments.runner import component_cache_identity

    path = tmp_path / "model"
    path.mkdir()
    config = path / "config.json"
    config.write_text('{"revision": "old"}')
    options = {role: str(path)}
    component = ComponentSpec("external", {"kwargs": options} if nested else options)
    before = component_cache_identity(component)
    assert any(item.get("path") == str(path) for item in before)
    config.write_text('{"revision": "new"}')
    assert component_cache_identity(component) != before


def test_language_expert_dependencies_are_recursive(tmp_path):
    from opendetectrl.core.specs import ComponentSpec
    from opendetectrl.experiments.runner import component_cache_identity

    model = tmp_path / "model"
    model.mkdir()
    config = model / "config.json"
    config.write_text('{"version": 1}')
    spec = ComponentSpec(
        "language_moe",
        {"experts": {"en": {"name": "trained_classifier", "kwargs": {"model_path": str(model)}}}},
    )
    before = component_cache_identity(spec)
    assert before
    config.write_text('{"version": 2}')
    assert before != component_cache_identity(spec)


def test_unimplemented_backend_visualization_is_not_marked_available():
    from types import SimpleNamespace
    from opendetectrl.adapters.markllm import MarkLLMAdapter

    marker = SimpleNamespace(
        generate_watermarked_text=lambda prompt: "marked " + prompt,
        generate_unwatermarked_text=lambda prompt: "plain " + prompt,
        detect_watermark=lambda text: {"score": 0.0, "is_watermarked": False},
        get_data_for_visualization=lambda text: None,
    )
    row = MarkLLMAdapter(watermarker=marker).run(["doc"], save_text=True)[0]
    assert row["visualization_status"] == "not_available_in_backend"
    assert "visualization" not in row and "unwatermarked_visualization" not in row


def test_external_mgteval_load_lifecycle_and_calibration_separation(monkeypatch):
    import sys
    from types import ModuleType
    from opendetectrl.adapters.worker import execute

    calls = []

    class Detector:
        is_loaded = False

        def __init__(self, **kwargs):
            assert kwargs["auto_calibrate"] is False

        def load(self):
            calls.append("load")
            self.is_loaded = True

        def score_batch(self, texts):
            assert self.is_loaded
            return np.arange(len(texts), dtype=float)

    package = ModuleType("mgt_eval")
    package.__path__ = []
    module = ModuleType("mgt_eval.detectors")
    module.get_detector_cls = lambda name: Detector
    monkeypatch.setitem(sys.modules, "mgt_eval", package)
    monkeypatch.setitem(sys.modules, "mgt_eval.detectors", module)
    payload = {
        "schema_version": 1,
        "backend": "mgteval",
        "method": "mock",
        "kwargs": {},
        "texts": ["a", "b"],
        "seed": 0,
    }
    result = execute(payload)
    assert result["scores"] == [0, 1] and calls == ["load"]
    assert payload["kwargs"] == {}


@pytest.mark.parametrize("task", ["attribution", "incremental"])
def test_unsupported_adversarial_combinations_are_explicit(tmp_path, task):
    from opendetectrl.training.tasks import run_training_task

    spec = ExperimentSpec(
        task=task, output_dir=str(tmp_path), training=TrainingSpec(adversarial={"enabled": True})
    )
    with pytest.raises(ValueError, match="仅支持"):
        run_training_task(ExperimentRunner(spec, isolated=False), training_records())


@pytest.mark.parametrize("n,order", [(7, 2), (5, 3), (4, 1), (3, 0)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_adadetectgpt_author_basis_matches_independent_scipy(n, order, dtype):
    torch = pytest.importorskip("torch")
    scipy = pytest.importorskip("scipy.interpolate")
    from opendetectrl.adapters.worker import _adadetectgpt_spline_basis

    start, end = -32.0, 0.0
    x = torch.tensor([-100, -32, -27, -16, -0.01, 0], dtype=getattr(torch, dtype)).reshape(1, 2, 3)
    width = end - start
    left, right = start - width * 0.001, end + width * 0.001
    step = (right - left) / (n - order)
    knots = torch.linspace(left - step * order, right + step * order, n + order + 1).numpy()
    expected = scipy.BSpline(knots, np.eye(n), order)(x.clamp_min(start).numpy())
    got = _adadetectgpt_spline_basis(x, start, end, n, order)
    assert got.shape == (*x.shape, n) and got.dtype == x.dtype
    np.testing.assert_allclose(got.numpy(), expected, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(got.sum(-1).numpy(), 1.0, atol=1e-6)
    assert torch.equal(got.reshape(-1, n)[0], got.reshape(-1, n)[1])
    assert _adadetectgpt_spline_basis(x[:, :0], start, end, n, order).shape == (1, 0, 3, n)


def adadetectgpt_contract_backend(monkeypatch):
    """仅验证实例隔离与错误契约，不作为真实后端验收证据。"""
    import sys
    from types import ModuleType, SimpleNamespace
    import opendetectrl.integrations.catalog as catalog

    module = ModuleType("detectzoo.detectors.text.ada_detect_gpt")
    module.__file__ = __file__

    def old_basis(*args):
        raise RuntimeError("原始维度错误")

    # 模拟上游函数的真实 globals 引用；生产修复仍需真实源码身份核验。
    from types import FunctionType

    module._bspline_basis = old_basis

    def apply(x, beta, start, end, n, order, intercept):
        return globals()["_bspline_basis"](x, start, end, n, order)

    def call(self, x):
        return globals()["_apply_witness"](
            x,
            self.beta_list,
            self.spline_start,
            self.spline_end,
            self.n_bases,
            self.spline_order,
            True,
        )

    module._apply_witness = FunctionType(
        apply.__code__, {"_bspline_basis": old_basis, "globals": globals}
    )
    Detector = type(
        "Detector",
        (),
        {
            "predict": FunctionType(
                call.__code__, {"_apply_witness": module._apply_witness, "globals": globals}
            )
        },
    )
    module.AdaDetectGPTDetector = Detector
    monkeypatch.setitem(sys.modules, module.__name__, module)
    source = {
        "catalog_revision_verified": True,
        "module_path": __file__,
        "module_sha256": "contract-only",
    }
    monkeypatch.setattr(catalog, "backend_runtime", lambda *args: source)
    detector = Detector()
    detector.n_bases, detector.spline_order = 7, 2
    detector.spline_start, detector.spline_end = -32.0, 0.0
    detector.beta_list = [0.0] * 8
    return SimpleNamespace(module=module, detector=detector, source=source)


def test_adadetectgpt_repair_is_instance_local(monkeypatch):
    torch = pytest.importorskip("torch")
    from opendetectrl.adapters.worker import _repair_adadetectgpt

    backend = adadetectgpt_contract_backend(monkeypatch)
    cls = backend.module.AdaDetectGPTDetector
    original_predict, original_basis = cls.predict, backend.module._bspline_basis
    x = torch.tensor([-32.0, -16.0, 0.0])
    with pytest.raises(RuntimeError, match="原始"):
        backend.detector.predict(x)
    patch = _repair_adadetectgpt(backend.detector, backend.source)
    assert backend.detector.predict(x).shape == (3, 7)
    assert patch["upstream_unmodified"] is True
    assert patch["official_equivalence_verified"] is False
    assert cls.predict is original_predict and backend.module._bspline_basis is original_basis
    with pytest.raises(RuntimeError, match="原始"):
        original_predict(backend.detector, x)


@pytest.mark.parametrize(
    "changes",
    [
        {"n_bases": 2},
        {"spline_order": -1},
        {"n_bases": True},
        {"spline_order": 1.5},
        {"spline_start": float("nan")},
        {"spline_end": -32.0},
        {"beta_list": [0.0] * 9},
        {"beta_list": [[0.0] * 8]},
        {"beta_list": [float("inf")] * 8},
    ],
)
def test_adadetectgpt_repair_rejects_invalid_configuration(monkeypatch, changes):
    pytest.importorskip("torch")
    from opendetectrl.adapters.worker import _repair_adadetectgpt

    backend = adadetectgpt_contract_backend(monkeypatch)
    for name, value in changes.items():
        setattr(backend.detector, name, value)
    with pytest.raises(ValueError, match="AdaDetectGPT"):
        _repair_adadetectgpt(backend.detector, backend.source)
    assert "predict" not in backend.detector.__dict__


@pytest.mark.parametrize("which", ["runtime", "source"])
def test_adadetectgpt_repair_rejects_unverified_source(monkeypatch, which):
    pytest.importorskip("torch")
    from opendetectrl.adapters.worker import _repair_adadetectgpt

    backend = adadetectgpt_contract_backend(monkeypatch)
    runtime = dict(backend.source)
    (runtime if which == "runtime" else backend.source)["catalog_revision_verified"] = False
    with pytest.raises(ValueError, match="冻结"):
        _repair_adadetectgpt(backend.detector, runtime)


@pytest.mark.parametrize("mode", [None, "bad", False, 1])
def test_adadetectgpt_invalid_spline_mode_is_rejected(monkeypatch, mode):
    import sys
    from types import ModuleType
    from opendetectrl.adapters.worker import execute

    module = ModuleType("detectzoo")
    monkeypatch.setitem(sys.modules, "detectzoo", module)
    with pytest.raises(ValueError, match="adadetectgpt_spline"):
        execute(
            {
                "schema_version": 1,
                "backend": "detectzoo",
                "method": "adadetectgpt",
                "kwargs": {"adadetectgpt_spline": mode},
                "texts": [],
                "seed": 0,
            }
        )
