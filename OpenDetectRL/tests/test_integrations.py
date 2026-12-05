"""新实验平台的无网络、无权重测试，不表示真实检测器验收。"""

import json
import random
from dataclasses import replace

import numpy as np
import pytest

from opendetectrl.core.specs import ComponentSpec, ConfigurationError, DataSpec, ExperimentSpec
from opendetectrl.datasets.base import DatasetSample
from opendetectrl.datasets.provenance import audit_splits, manifest, sample_id, training_splits
from opendetectrl.datasets.readers import RecordReader, load_samples
from opendetectrl.evaluation.calibration import ProbabilityCalibrator
from opendetectrl.evaluation.statistics import bootstrap_auc, probability_metrics, ranking_curves
from opendetectrl.experiments.artifacts import ArtifactStore, capture_rng, restore_rng
from opendetectrl.experiments.config import load_config, redact_message, reject_secrets
from opendetectrl.experiments.runner import ExperimentRunner
from opendetectrl.reporting.html import render_report


@pytest.mark.parametrize(
    "bad",
    [
        {"unknown": 1},
        {"schema_version": 2},
        {"seed": True},
        {"batch_size": 0},
        {"max_attempts": -1},
        {"data": {"full_dataset": True}},
        {"data": {"languages": "en"}},
        {"detectors": [{"name": "x", "bad": 1}]},
        {"evaluation": {"target_fprs": [2]}},
        {"evaluation": {"deterministic": "yes"}},
    ],
)
def test_strict_specs(bad):
    with pytest.raises(ConfigurationError):
        ExperimentSpec.from_dict(bad)


def test_defaults_and_roundtrip():
    spec = ExperimentSpec()
    assert (spec.seed, spec.batch_size, spec.max_attempts) == (0, 32, 10)
    assert spec.data.languages == ["en"] and spec.data.n_per_group == 50
    assert ExperimentSpec.from_dict(spec.to_dict()) == spec
    assert DataSpec(full_dataset=True, n_per_group=None).full_dataset


@pytest.mark.parametrize(
    "value", [{"api_key": "example"}, {"kwargs": {"token": "hidden"}}, {"x": "Bearer secretvalue"}]
)
def test_config_credentials_are_rejected(value):
    with pytest.raises(ConfigurationError):
        reject_secrets(value)


def test_config_load_and_redact(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"seed": 3}))
    assert load_config(path).seed == 3
    monkeypatch.setenv("EXAMPLE_API_KEY", "secret_for_test")
    assert "secret_for_test" not in redact_message("secret_for_test")


@pytest.mark.parametrize("suffix", ["json", "jsonl", "csv"])
def test_record_readers(tmp_path, suffix):
    rows = [
        {"body": "a human", "kind": "H", "part": "train", "origin": "doc1"},
        {"body": "an ai", "kind": "M", "part": "test", "origin": "doc2"},
    ]
    path = tmp_path / ("data." + suffix)
    if suffix == "json":
        path.write_text(json.dumps(rows))
    elif suffix == "jsonl":
        path.write_text("\n".join(json.dumps(row) for row in rows))
    else:
        path.write_text("body,kind,part,origin\na human,H,train,doc1\nan ai,M,test,doc2\n")
    spec = DataSpec(
        path=str(path),
        columns={"text": "body", "label": "kind", "split": "part", "source_id": "origin"},
        labels={"H": 0, "M": 1},
        full_dataset=True,
        n_per_group=None,
    )
    assert load_samples(spec, "train")[0].label == 0
    assert load_samples(spec, "test")[0].metadata["source_id"] == "doc2"


def test_unlabeled_and_unmapped_records_rejected():
    with pytest.raises(ValueError):
        RecordReader().parse({"text": "x", "label": "human"})
    with pytest.raises(ValueError):
        RecordReader().parse({"text": "x"})


def test_manifest_and_leakage():
    a = DatasetSample("a", 0, metadata={"source_id": "doc"})
    b = DatasetSample("b", 1, metadata={"source_id": "doc"})
    assert sample_id(a) != sample_id(b)
    assert manifest([a, b])["sha256"] != manifest([b, a])["sha256"]
    assert audit_splits({"train": [a], "test": [b]})["overlaps"][0]["source_overlap"] == 1


def test_training_split_is_grouped_and_rejects_leakage():
    samples = [
        DatasetSample(f"{i}-{label}", label, metadata={"source_id": str(i)})
        for i in range(20)
        for label in (0, 1)
    ]
    test = [DatasetSample("heldout-" + str(label), label) for label in (0, 1)]
    splits = training_splits(samples, test)
    assert [len(splits[k]) for k in ("train", "validation", "calibration", "test")] == [32, 4, 4, 2]
    assert splits == training_splits(samples, test)
    with pytest.raises(ValueError):
        training_splits(samples, [samples[0]])


@pytest.mark.parametrize("method", ["logistic", "isotonic"])
def test_probability_calibration_roundtrip(tmp_path, method):
    scores = [-2, -1, 1, 2, np.nan]
    labels = [0, 0, 1, 1, 1]
    calibrator = ProbabilityCalibrator(method).fit(scores, labels)
    probs = calibrator.predict(scores)
    assert np.isnan(probs[-1]) and probs[0] < probs[3]
    calibrator.save(tmp_path / "calibrator.json")
    np.testing.assert_allclose(
        ProbabilityCalibrator.load(tmp_path / "calibrator.json").predict(scores), probs
    )
    with pytest.raises(ValueError):
        calibrator.fit(scores, labels, split="test")


def test_probability_and_ranking_metrics():
    result = probability_metrics([0, 0, 1, 1], [0, 0, 1, 1])
    assert result["ece"] == result["brier"] == 0
    assert result["risk_coverage"]["risk"] == [0, 0, 0, 0]
    assert ranking_curves([0, 1], [0.1, 0.9])["pr_auc_trapezoid"] == 1
    with pytest.raises(ValueError):
        probability_metrics([0, 1], [-1, 2])


@pytest.mark.parametrize("mode", ["iid", "stratified", "group"])
def test_bootstrap_paired(mode):
    y, s = [0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]
    result = bootstrap_auc(
        y, s, iterations=30, mode=mode, groups=["a", "a", "b", "b"], other_scores=s
    )
    assert result["paired"] and result["estimate"] == result["lower"] == result["upper"] == 0
    assert result == bootstrap_auc(
        y, s, iterations=30, mode=mode, groups=["a", "a", "b", "b"], other_scores=s
    )


def test_transaction_and_rng_resume(tmp_path):
    store = ArtifactStore(tmp_path)
    random.seed(0)
    np.random.seed(0)
    first = (random.random(), np.random.rand())
    state = capture_rng()
    second = (random.random(), np.random.rand())
    restore_rng(state)
    assert (random.random(), np.random.rand()) == second
    store.commit_batch("a", [{"score": first[0]}], 1, state)
    with pytest.raises(ValueError):
        store.commit_batch("a", [{"score": 1}], 3, state)
    assert store.checkpoint("a")["offset"] == 1


class StochasticDetector:
    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after
        self._scoring = False

    def score(self, texts):
        if not self._scoring:
            random.seed(0)
            np.random.seed(0)
        self.calls += 1
        if self.fail_after and self.calls > self.fail_after:
            raise RuntimeError("模拟中断")
        return np.asarray([random.random() + np.random.rand() for _ in texts])


def test_runner_resumes_without_reseeding(tmp_path):
    spec = ExperimentSpec.from_dict(
        {"output_dir": str(tmp_path / "resume"), "batch_size": 2, "detectors": [{"name": "mock"}]}
    )
    samples = [DatasetSample("sample" + str(i), i % 2) for i in range(8)]
    component = spec.detectors[0]
    runner = ExperimentRunner(spec, lambda c: StochasticDetector(fail_after=1))
    task, partial = runner.score_component(component, samples, "test")
    assert len(partial) == 2 and runner.store.get(task)["state"] == "fail"
    runner = ExperimentRunner(spec, lambda c: StochasticDetector())
    resumed_task, resumed = runner.score_component(component, samples, "test")
    assert task == resumed_task and runner.store.get(task)["state"] == "pass"
    complete = ExperimentRunner(
        replace(spec, output_dir=str(tmp_path / "complete")), lambda c: StochasticDetector()
    )
    _, expected = complete.score_component(component, samples, "test")
    np.testing.assert_array_equal(resumed, expected)
    assert all("text" not in row for row in runner.store.checkpoint(task)["rows"])


def test_runner_fixed_threshold_and_html_escape(tmp_path):
    spec = ExperimentSpec.from_dict(
        {
            "output_dir": str(tmp_path),
            "detectors": [{"name": "diagnostic_length"}],
            "evaluation": {"bootstrap_iterations": 10},
        }
    )
    samples = {
        split: [DatasetSample("tiny", 0), DatasetSample("very long artificial sentence", 1)]
        for split in ("train", "test")
    }
    report = ExperimentRunner(spec, isolated=False).run(samples)
    entry = report["results"]["diagnostic_length"]
    assert entry["status"] == "pass" and entry["overall"]["roc_auc"] == 1
    assert (tmp_path / report["run_id"] / "report.json").is_file()
    rendered = render_report({"results": {"<script>evil</script>": {"status": "pass"}}})
    assert "<script>evil</script>" not in rendered and "&lt;script&gt;" in rendered


def test_own_rng_and_custom_state_restore():
    from opendetectrl.experiments.state import capture_detector_state, restore_detector_state

    class Detector:
        def __init__(self):
            self.rng = random.Random(7)
            self.np_rng = np.random.RandomState(7)
            self.counter = 0

        def checkpoint_state(self):
            return {"counter": self.counter}

        def restore_checkpoint_state(self, state):
            self.counter = state["counter"]

    first = Detector()
    first.counter = 8
    first.rng.random()
    first.np_rng.rand()
    state = capture_detector_state(first)
    restored = Detector()
    restore_detector_state(restored, state)
    assert restored.counter == 8
    assert restored.rng.random() == first.rng.random()
    assert restored.np_rng.rand() == first.np_rng.rand()


def test_threshold_artifact_and_score_cache_are_separate(tmp_path):
    spec = ExperimentSpec.from_dict(
        {
            "output_dir": str(tmp_path),
            "task": "calibrate",
            "detectors": [{"name": "diagnostic_length"}],
        }
    )
    train = [DatasetSample("short", 0), DatasetSample("long artificial generated sentence", 1)]
    runner = ExperimentRunner(spec, isolated=False)
    calibration = runner.run({"train": train})["results"]["diagnostic_length"]
    spec = replace(
        spec,
        task="detect",
        evaluation=replace(spec.evaluation, threshold_artifact=calibration["threshold_artifact"]),
    )
    report = ExperimentRunner(spec, isolated=False).run({"test": train})
    entry = report["results"]["diagnostic_length"]
    assert entry["status"] == "pass"
    predictions = json.loads(open(entry["predictions_path"], encoding="utf-8").read())[
        "predictions"
    ]
    assert [p["prediction"] for p in predictions] == ["human", "ai"]
    a = ExperimentRunner(spec, isolated=False)
    b = ExperimentRunner(
        replace(spec, evaluation=replace(spec.evaluation, fixed_threshold=99)), isolated=False
    )
    assert (
        a.score_component(spec.detectors[0], train, "test")[0]
        == b.score_component(spec.detectors[0], train, "test")[0]
    )


def test_observer_classifies_fills_without_modifying_algorithm(tmp_path):
    class Detector:
        def _get_perturbations(self, texts):
            return [[""] for _ in texts]

        def score(self, texts):
            self._get_perturbations(texts)
            return np.full(len(texts), np.nan)

    detector = Detector()
    spec = ExperimentSpec(output_dir=str(tmp_path))
    runner = ExperimentRunner(spec, lambda c: detector)
    task, scores = runner.score_component(
        ComponentSpec("mock"), [DatasetSample("input", 0)], "test"
    )
    rows = runner.store.checkpoint(task)["rows"]
    assert rows[0]["invalid_reason"] == "mask_fill_failed"
    assert rows[0]["perturbation_fills"] == {"requested": 1, "nonempty_texts": 0}
    assert np.isnan(scores[0])
    assert "_get_perturbations" not in vars(detector)


def test_native_inventory_and_external_namespaces():
    from opendetectrl import list_detectors
    from opendetectrl.integrations.catalog import method_catalog, native_inventory, SOURCES

    rows = native_inventory()
    assert {row["name"] for row in rows} == set(list_detectors())
    assert all(row["reference_review"] == "unverified" for row in rows)
    catalog = method_catalog()
    assert catalog["detectzoo:adadetectgpt"]["verification"] == "unverified"
    assert len(SOURCES) == 8 and all(len(value["revision"]) == 40 for value in SOURCES.values())


@pytest.mark.parametrize(
    "section,value",
    [
        ("model", {"name": "x", "revision": 2}),
        ("model", {"name": "x", "device": []}),
        ("data", {"path": []}),
        ("data", {"name": False}),
        ("data", {"group_key": 0}),
        ("data", {"train_split": "test"}),
        ("data", {"calibration_split": "test"}),
        ("data", {"columns": {"text": ""}}),
        ("training", {"resume_checkpoint": []}),
        ("evaluation", {"threshold_artifact": ""}),
    ],
)
def test_acceptance_config_rejects_invalid_optional_fields(section, value):
    config = (
        {"detectors": [{"name": "mock", "model": value}]}
        if section == "model"
        else {section: value}
    )
    with pytest.raises(ConfigurationError):
        ExperimentSpec.from_dict(config)


def test_acceptance_cancel_requires_explicit_resume(tmp_path):
    spec = ExperimentSpec.from_dict(
        {"output_dir": str(tmp_path), "detectors": [{"name": "diagnostic_length"}]}
    )
    runner = ExperimentRunner(spec, isolated=False)
    rows = [DatasetSample("input", 0)]
    component = spec.detectors[0]
    task, _ = runner.score_component(component, rows, "test")
    runner.cancel(task)
    runner.score_component(component, rows, "test")
    assert runner.store.get(task)["state"] == "cancelled"
    runner.score_component(component, rows, "test", resume=True)
    assert runner.store.get(task)["state"] == "pass"


def test_acceptance_cancel_during_final_batch_is_not_success(tmp_path):
    spec = ExperimentSpec.from_dict({"output_dir": str(tmp_path), "detectors": [{"name": "mock"}]})

    class Detector:
        def score(self, texts):
            for task in runner.store.tasks():
                if task["state"] == "running":
                    runner.cancel(task["id"])
            return np.zeros(len(texts))

    runner = ExperimentRunner(spec, lambda c: Detector())
    task, _ = runner.score_component(spec.detectors[0], [DatasetSample("x", 0)], "test")
    assert runner.store.get(task)["state"] == "cancelled"


def test_acceptance_failed_data_load_does_not_stay_running(tmp_path):
    spec = ExperimentSpec.from_dict(
        {
            "output_dir": str(tmp_path),
            "data": {"path": str(tmp_path / "missing.jsonl")},
            "detectors": [{"name": "diagnostic_length"}],
        }
    )
    runner = ExperimentRunner(spec, isolated=False)
    with pytest.raises(FileNotFoundError):
        runner.run()
    assert runner.store.get(runner.run_id)["state"] == "fail"
    assert runner.store.get(runner.run_id)["detail"]["reason"] == "missing_artifact"


def test_acceptance_save_text_setting_invalidates_cache(tmp_path):
    spec = ExperimentSpec.from_dict(
        {"output_dir": str(tmp_path), "detectors": [{"name": "diagnostic_length"}]}
    )
    rows = [DatasetSample("original private input", 0)]
    runner = ExperimentRunner(spec, isolated=False)
    first, _ = runner.score_component(spec.detectors[0], rows, "test")
    spec = replace(spec, evaluation=replace(spec.evaluation, save_text=True))
    runner = ExperimentRunner(spec, isolated=False)
    second, _ = runner.score_component(spec.detectors[0], rows, "test")
    assert first != second
    assert "text" not in runner.store.checkpoint(first)["rows"][0]
    assert runner.store.checkpoint(second)["rows"][0]["text"] == rows[0].text


def test_acceptance_corrupt_checkpoint_cannot_be_appended(tmp_path):
    store = ArtifactStore(tmp_path)
    store.commit_batch("x", [{"score": 1}], 1, capture_rng())
    with store.connection() as db:
        raw = json.loads(db.execute("SELECT payload FROM checkpoints WHERE id='x'").fetchone()[0])
        raw["rows"][0]["score"] = 99
        db.execute("UPDATE checkpoints SET payload=? WHERE id='x'", (json.dumps(raw),))
    with pytest.raises(ValueError, match="完整性"):
        store.commit_batch("x", [{"score": 2}], 2, capture_rng())


@pytest.mark.parametrize("broken", ["empty_index", "empty_weight", "outside_shard"])
def test_acceptance_model_preflight_rejects_incomplete_weights(tmp_path, broken):
    from opendetectrl.core.model_manager import ModelManager
    from opendetectrl.core.specs import ModelSpec

    (tmp_path / "config.json").write_text("{}")
    if broken == "empty_weight":
        (tmp_path / "model.safetensors").write_bytes(b"")
    else:
        weight_map = {} if broken == "empty_index" else {"w": "../outside.safetensors"}
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
    with pytest.raises((ValueError, FileNotFoundError)):
        ModelManager().check(ModelSpec(str(tmp_path)))


def test_acceptance_model_preflight_allows_hf_blob_links_and_ignores_unused_format(tmp_path):
    from opendetectrl.core.model_manager import ModelManager
    from opendetectrl.core.specs import ModelSpec

    snapshot = tmp_path / "snapshots" / "commit"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    blob = tmp_path / "weight_blob"
    blob.write_bytes(b"fixture")
    (snapshot / "model.safetensors").symlink_to(blob)
    (snapshot / "pytorch_model.bin.index.json").write_text('{"weight_map":{"w":"missing.bin"}}')
    result = ModelManager().check(ModelSpec(str(snapshot)))
    assert result["path"] == str(snapshot) and result["revision"] == "commit"


def test_acceptance_model_resolution_is_local_and_revision_pinned(monkeypatch, tmp_path):
    from opendetectrl.core.model_manager import ModelManager
    from opendetectrl.core.specs import ModelSpec

    huggingface_hub = pytest.importorskip("huggingface_hub")

    calls = []

    def resolve(name, **kwargs):
        calls.append((name, kwargs))
        raise FileNotFoundError("cache unavailable")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", resolve)
    manager = ModelManager()
    assert manager.resolve(ModelSpec(str(tmp_path))) == str(tmp_path)
    with pytest.raises(FileNotFoundError):
        manager.resolve(ModelSpec("org/model", revision="fixed-commit"))
    assert len(calls) == 1
    assert calls[0][1]["local_files_only"] is True and calls[0][1]["revision"] == "fixed-commit"


def test_acceptance_fast_model_role_cannot_alias_wrong_reference(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import opendetectrl
    from opendetectrl.core.model_manager import ModelManager
    from opendetectrl.core.specs import ModelSpec
    from opendetectrl.core.config import DEFAULT_PROXY_MODEL

    loaded, constructed = [], []

    def source(spec):
        loaded.append(spec)
        return SimpleNamespace(model_name_or_path="/cached/" + spec.name)

    monkeypatch.setattr(ModelManager, "source", lambda _, spec: source(spec))
    monkeypatch.setattr(
        opendetectrl,
        "load_detector",
        lambda name, **kwargs: constructed.append(kwargs) or SimpleNamespace(),
    )
    spec = ExperimentSpec(output_dir=str(tmp_path))
    runner = ExperimentRunner(spec, isolated=False)
    runner._load_detector(
        ComponentSpec(
            "fast_detect_gpt",
            {"sampling_model_name": DEFAULT_PROXY_MODEL},
            ModelSpec("custom/instruct", device="cpu"),
        )
    )
    kwargs = constructed[-1]
    assert kwargs["scoring_model_name"] == "/cached/custom/instruct"
    assert kwargs["sampling_model"] is not kwargs["scoring_model"]
    assert kwargs["sampling_model_name"] == "/cached/" + DEFAULT_PROXY_MODEL
    assert all(value.local_files_only for value in loaded)


def test_acceptance_isolated_cancel_returns_terminal_state(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    spec = ExperimentSpec.from_dict(
        {"output_dir": str(tmp_path), "detectors": [{"name": "diagnostic_length"}]}
    )
    runner = ExperimentRunner(spec)
    runner.store.update(runner.run_id, "running")
    rows = [DatasetSample("input", 0)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(runner.score_component, spec.detectors[0], rows, "test")
        import time

        deadline = time.monotonic() + 10
        while not runner.store.tasks() or len(runner.store.tasks()) < 2:
            if time.monotonic() > deadline:
                pytest.fail("worker 没有启动")
            time.sleep(0.01)
        runner.cancel(runner.run_id)
        task, _ = pending.result(timeout=15)
    assert runner.store.get(task)["state"] == "cancelled"


@pytest.mark.parametrize(
    "method,parameters",
    [
        ("logistic", {}),
        ("logistic", {"coefficient": None, "intercept": 0}),
        ("logistic", {"coefficient": float("nan"), "intercept": 0}),
        ("logistic", {"coefficient": True, "intercept": 0}),
        ("isotonic", {"x": [1, 0], "y": [0, 1]}),
        ("isotonic", {"x": [0, 1], "y": [1, 0]}),
        ("isotonic", {"x": [0, 1], "y": [0, 2]}),
        ("isotonic", {"x": [0, 1], "y": [0]}),
    ],
)
def test_calibrator_load_rejects_invalid_parameters(tmp_path, method, parameters):
    original = ProbabilityCalibrator().fit([0, 1], [0, 1]).to_dict()
    original.pop("checksum")
    original.update(method=method, parameters=parameters)
    path = tmp_path / "calibrator.json"
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError):
        ProbabilityCalibrator.load(path)


@pytest.mark.parametrize("damage", ["checksum", "test_source", "bad_count", "bad_version"])
def test_calibrator_provenance_and_integrity_are_checked(tmp_path, damage):
    value = ProbabilityCalibrator().fit([0, 1], [0, 1]).to_dict()
    if damage == "checksum":
        value["parameters"]["intercept"] += 1
    else:
        value.pop("checksum")
        if damage == "test_source":
            value["provenance"]["split"] = "test"
        elif damage == "bad_count":
            value["provenance"]["n_filtered"] = 99
        else:
            value["schema_version"] = True
    path = tmp_path / "calibrator.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        ProbabilityCalibrator.load(path)


def test_isolated_worker_has_offline_diagnostic_flow(tmp_path):
    spec = ExperimentSpec.from_dict(
        {"output_dir": str(tmp_path), "detectors": [{"name": "diagnostic_length"}]}
    )
    rows = [DatasetSample("x", 0), DatasetSample("x y z", 1)]
    result = ExperimentRunner(spec).run({"train": rows, "test": rows})
    assert result["results"]["diagnostic_length"]["overall"]["roc_auc"] == 1
