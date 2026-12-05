"""适配、任务和 Web API 的离线契约验证。"""

import json
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from opendetectrl.core.specs import ComponentSpec, ExperimentSpec, ModelSpec, TrainingSpec
from opendetectrl.datasets.base import DatasetSample
from opendetectrl.datasets.builder import DatasetBuilder, OpenAICompatibleGenerator
from opendetectrl.evaluation.quality import text_quality
from opendetectrl.experiments.runner import ExperimentRunner
from opendetectrl.experiments.tasks import attack_samples
from opendetectrl.training.tasks import attribution_samples, fewshot_samples, multiclass_metrics


def test_builder_preserves_pairing_and_budget():
    class Generator:
        model = "mock"

        def generate(self, prompt):
            return "generated " + prompt

    samples = [DatasetSample("human", 0, metadata={"split": "train"})]
    rows = DatasetBuilder(Generator(), max_samples=1).build(samples)
    assert [s.label for s in rows] == [0, 1]
    assert rows[1].metadata["base_id"]
    assert rows[1].metadata["split"] == "train"
    with pytest.raises(ValueError):
        DatasetBuilder(Generator(), max_samples=0).build(samples)
    with pytest.raises(ValueError):
        DatasetBuilder(Generator()).build([DatasetSample("ai", 1)])


def test_generation_missing_authority_and_safe_endpoint(monkeypatch):
    monkeypatch.delenv("TEST_KEY", raising=False)
    with pytest.raises(FileNotFoundError):
        OpenAICompatibleGenerator("mock", key_env="TEST_KEY").generate("x")
    with pytest.raises(ValueError):
        OpenAICompatibleGenerator("mock", endpoint="http://example.com")
    OpenAICompatibleGenerator("mock", parameters={"max_tokens": 12})


def test_quality_is_not_semantic_guarantee():
    result = text_quality("one two", "one three")
    assert result["word_edit_ratio"] > 0
    assert result["semantic_similarity"] is None
    encoder = SimpleNamespace(encode=lambda rows: [[1, 0], [1, 0]])
    assert text_quality("x", "y", semantic_encoder=encoder)["semantic_similarity"] == 1


def test_attack_content_shared_and_persistent_opt_in(tmp_path):
    spec = ExperimentSpec.from_dict(
        {"output_dir": str(tmp_path), "evaluation": {"save_text": True}}
    )
    runner = ExperimentRunner(spec, isolated=False)
    samples = [DatasetSample("human", 0), DatasetSample("machine generated", 1)]
    component = ComponentSpec("format_noise", {"ratio": 1})
    a, quality, key = attack_samples(runner, component, samples)
    b, _, same = attack_samples(runner, component, samples)
    assert a is b and key == same
    assert a[0] == samples[0] and a[1].text != samples[1].text
    assert quality[0]["index"] == 1
    persisted, _, _ = attack_samples(ExperimentRunner(spec, isolated=False), component, samples)
    assert [s.text for s in persisted] == [s.text for s in a]
    with pytest.raises(ValueError):
        attack_samples(runner, ComponentSpec("format_noise", target_dependent=True), samples)


def test_robustness_workflow_pairs_scores(tmp_path):
    spec = ExperimentSpec.from_dict(
        {
            "output_dir": str(tmp_path),
            "detectors": [{"name": "diagnostic_length"}],
            "attackers": [{"name": "format_noise", "kwargs": {"ratio": 1}}],
        }
    )
    samples = [DatasetSample("human", 0), DatasetSample("long ai generated passage", 1)]
    report = ExperimentRunner(spec, isolated=False).run({"train": samples, "test": samples})
    attack = report["results"]["diagnostic_length"]["attacks"]["format_noise"]
    assert attack["status"] == "pass" and attack["n_paired"] == 2
    assert attack["asr_denominator"] == 1 and attack["auroc_drop"] == 0


def test_isolated_task_and_timeout(tmp_path):
    spec = ExperimentSpec.from_dict(
        {"task": "attack", "output_dir": str(tmp_path), "attackers": [{"name": "format_noise"}]}
    )
    rows = [DatasetSample("human", 0), DatasetSample("machine", 1)]
    result = ExperimentRunner(spec).run({"test": rows})
    assert result["results"]["format_noise"]["status"] == "pass"
    spec = ExperimentSpec.from_dict(
        {
            "output_dir": str(tmp_path / "timeout"),
            "detectors": [{"name": "diagnostic_length"}],
            "evaluation": {"timeout_seconds": 0.001},
        }
    )
    task, _ = ExperimentRunner(spec).score_component(spec.detectors[0], rows, "test")
    assert ExperimentRunner(spec).store.get(task)["detail"]["reason"] == "timeout"


def test_external_backend_contract_without_install(monkeypatch):
    from opendetectrl.adapters.worker import execute

    module = ModuleType("detectzoo")
    module.load_detector = lambda name, **kwargs: SimpleNamespace(
        predict=lambda text: SimpleNamespace(score=len(text))
    )
    monkeypatch.setitem(sys.modules, "detectzoo", module)
    result = execute(
        {
            "schema_version": 1,
            "backend": "detectzoo",
            "method": "mock",
            "kwargs": {},
            "texts": ["x", "xx"],
            "seed": 0,
        }
    )
    assert result["scores"] == [1, 2]
    assert result["runtime"]["official_equivalence_verified"] is False


def test_external_tool_missing_dependencies_is_explicit():
    from opendetectrl.adapters.markllm import MarkLLMAdapter

    with pytest.raises(FileNotFoundError):
        MarkLLMAdapter()
    from opendetectrl.adapters.tool_worker import invoke_tool

    with pytest.raises(ValueError):
        invoke_tool("shell", {}, sys.executable)


def test_mock_watermark_pipeline_shared_baseline_and_privacy():
    from opendetectrl.adapters.markllm import MarkLLMAdapter

    calls = []

    class Watermarker:
        def generate_watermarked_text(self, prompt):
            calls.append(prompt)
            return "marked " + prompt

        def generate_unwatermarked_text(self, prompt):
            return "plain " + prompt

        def detect_watermark(self, text):
            return {
                "score": float(text.startswith("marked")),
                "is_watermarked": text.startswith("marked"),
            }

    attacker = SimpleNamespace(attack=lambda texts: ["changed " + text for text in texts])
    rows = MarkLLMAdapter(watermarker=Watermarker()).run(["prompt"], {"a": attacker, "b": attacker})
    assert calls == ["prompt"]
    assert set(rows[0]["attacks"]) == {"a", "b"}
    assert "watermarked_text" not in rows[0] and "text" not in rows[0]["attacks"]["a"]


def test_textattack_uses_budget_and_post_transformation_constraint(monkeypatch):
    from opendetectrl.adapters.textattack import TextAttackAdapter

    seen = {}
    attack = SimpleNamespace(constraints=[], goal_function=SimpleNamespace(query_budget=None))

    class Recipe:
        @staticmethod
        def build(wrapper):
            seen["wrapper"] = wrapper
            return attack

    module = ModuleType("textattack")
    module.AttackArgs = lambda **kw: seen.update(args=kw) or kw

    def attacker(a, dataset, args):
        return SimpleNamespace(
            attack_dataset=lambda: iter(
                [
                    SimpleNamespace(
                        num_queries=3,
                        perturbed_result=SimpleNamespace(
                            attacked_text=SimpleNamespace(text="changed")
                        ),
                    )
                ]
            )
        )

    module.Attacker = attacker
    monkeypatch.setitem(sys.modules, "textattack", module)
    for name in ("attack_recipes", "constraints.overlap", "datasets", "models.wrappers"):
        monkeypatch.setitem(sys.modules, "textattack." + name, ModuleType("textattack." + name))
    recipes = sys.modules["textattack.attack_recipes"]
    for name in ("TextFoolerJin2019", "TextBuggerLi2018", "DeepWordBugGao2018", "BAEGarg2019"):
        setattr(recipes, name, type(name, (Recipe,), {}))
    sys.modules["textattack.constraints.overlap"].MaxWordsPerturbed = lambda **kw: kw
    sys.modules["textattack.datasets"].Dataset = lambda rows: rows
    sys.modules["textattack.models.wrappers"].ModelWrapper = type("ModelWrapper", (), {})
    detector = SimpleNamespace(score=lambda values: np.ones(len(values)))
    adapter = TextAttackAdapter(detector, query_budget=7, max_percent=0.1)
    assert adapter.attack(["machine"]) == ["changed"]
    assert attack.goal_function.query_budget == seen["args"]["query_budget"] == 7
    assert attack.constraints == [{"max_percent": 0.1}]
    assert adapter.records[0]["query_count"] == 3


def test_task_templates_do_not_reuse_test():
    rows = [DatasetSample(f"human{i}", 0) for i in range(5)] + [
        DatasetSample(f"ai{i}", 1, generator="g") for i in range(5)
    ]
    assert len(fewshot_samples(rows, 2)) == 4
    assert [s.label for s in attribution_samples(rows, {"human": 0, "g": 2})] == [0] * 5 + [2] * 5
    assert multiclass_metrics([0, 2], [[1, 0, 0], [0, 0, 1]])["accuracy"] == 1


def test_web_runner_and_security(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from opendetectrl.server.app import create_app

    rows = [DatasetSample("short", 0), DatasetSample("long ai generated document", 1)]

    class Runner(ExperimentRunner):
        def run(self, samples=None):
            return super().run({"train": rows, "test": rows})

    app = create_app(tmp_path, runner_factory=lambda spec: Runner(spec, isolated=False))
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/").status_code == 200
        assert client.get("/app.js").status_code == 200
        config = {"detectors": [{"name": "diagnostic_length"}]}
        assert (
            client.post(
                "/runs", json=config, headers={"Origin": "https://evil.example"}
            ).status_code
            == 403
        )
        assert (
            client.post("/runs", json={"options": {"worker_python": "/bin/sh"}}).status_code == 422
        )
        assert client.post("/runs", json={"options": {"backend": "openai"}}).status_code == 422
        job = client.post("/runs", json=config).json()["id"]
        for _ in range(100):
            state = client.get("/runs/" + job).json()["state"]
            if state in ("pass", "fail"):
                break
            time.sleep(0.01)
        assert state == "pass"
        assert client.get(f"/runs/{job}/report").status_code == 200
        assert "event: done" in client.get(f"/runs/{job}/events").text
        assert (
            client.post(
                "/runs",
                json={"detectors": [{"name": "irm", "kwargs": {"artifact": "/etc/passwd"}}]},
            ).status_code
            == 422
        )


def test_cli_inference_without_ground_truth_or_text_persistence(tmp_path, capsys):
    from opendetectrl.cli import main

    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {"output_dir": str(tmp_path / "runs"), "detectors": [{"name": "diagnostic_length"}]}
        )
    )
    private_text = "unique_private_inference_sample words"
    assert main(["detect", str(path), "--text", private_text]) == 0
    summary = json.loads(capsys.readouterr().out)
    report = json.loads((tmp_path / "runs" / summary["run_id"] / "report.json").read_text())
    predictions = json.loads(
        Path(report["results"]["diagnostic_length"]["predictions_path"]).read_text()
    )
    assert predictions["predictions"][0]["prediction"] == "ai"
    for output in (tmp_path / "runs").rglob("*.json"):
        assert private_text not in output.read_text()


def test_plotting_from_saved_report(tmp_path):
    pytest.importorskip("matplotlib")
    from opendetectrl.reporting.plots import plot_report
    from opendetectrl.evaluation.statistics import binary_report

    report = {
        "results": {
            "mock": {"overall": binary_report([0, 1], [0.1, 0.9], 0.5, probabilities=[0.1, 0.9])}
        }
    }
    paths = plot_report(report, tmp_path)
    assert len(paths) == 4 and all(Path(path).stat().st_size > 0 for path in paths)


def test_native_s5_features_and_irm_ratio():
    torch = pytest.importorskip("torch")
    from opendetectrl.adapters.native import S5Detector, ImplicitRewardDetector

    class Encoding(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

        def to(self, device):
            return self

    def tokenize(text, **kwargs):
        return Encoding(input_ids=torch.tensor([[0, 1, 2]]))

    logits = torch.tensor([[[3.0, 2.0, 1.0], [1.0, 3.0, 2.0], [1.0, 2.0, 3.0]]])
    source = SimpleNamespace(
        device="cpu",
        tokenizer=tokenize,
        tokenize=tokenize,
        model=lambda **kw: SimpleNamespace(logits=logits, loss=torch.tensor(0.5)),
    )
    detector = S5Detector(source, [1, 0, 0, 0, 0])
    features = detector.features(["x"])[0]
    assert features[0] == -0.5 and features[2] == 2
    assert features[3] == pytest.approx(np.log(2)) and features[4] == pytest.approx(np.log(2) ** 2)
    assert detector.score(["x"])[0] == -0.5
    assert ImplicitRewardDetector(source, source).score(["x"])[0] == 0


@pytest.mark.parametrize(
    "response",
    [
        [],
        {"schema_version": 2, "scores": [1]},
        {"schema_version": True, "scores": [1]},
        {"schema_version": 1, "scores": [[1]]},
        {"schema_version": 1, "scores": [1, 2]},
        {"schema_version": 1, "scores": None},
        {"schema_version": 1, "scores": [1], "runtime": {"api_key": "secret_value"}},
    ],
)
def test_acceptance_external_response_is_validated(monkeypatch, response):
    from opendetectrl.adapters.worker import ExternalDetector
    import subprocess

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=json.dumps(response), stderr=""
        ),
    )
    detector = ExternalDetector("detectzoo", "mock")
    with pytest.raises(ValueError):
        detector.score(["input"])


def test_acceptance_web_blocks_traversal_symlinks_and_bad_hosts(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from opendetectrl.server.app import create_app

    root = tmp_path / "runs"
    root.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"text":"outside","label":0}')
    (root / "link.jsonl").symlink_to(outside)
    with TestClient(create_app(root), base_url="http://localhost") as client:
        for path in (str(outside), str(root / "link.jsonl"), str(root / ".." / "outside.jsonl")):
            response = client.post(
                "/runs", json={"data": {"path": path}, "detectors": [{"name": "diagnostic_length"}]}
            )
            assert response.status_code == 422
        assert client.get("/", headers={"Host": "evil.example"}).status_code == 400
        assert client.get("/runs/not-existing").status_code == 404
        assert client.get("/runs").json() == []


def test_acceptance_attack_cache_invalidation_and_no_text_persistence(tmp_path):
    from dataclasses import replace

    spec = ExperimentSpec(output_dir=str(tmp_path))
    rows = [
        DatasetSample("unique human document", 0),
        DatasetSample("unique artificial document", 1),
    ]
    component = ComponentSpec("format_noise", {"ratio": 1})
    first = ExperimentRunner(spec, isolated=False)
    a, _, key1 = attack_samples(first, component, rows)
    assert attack_samples(first, component, rows)[0] is a
    second = ExperimentRunner(replace(spec, seed=1), isolated=False)
    _, _, key2 = attack_samples(second, component, rows)
    assert key1 != key2
    second.code_version = "different-code"
    _, _, key3 = attack_samples(second, component, rows)
    assert key3 not in (key1, key2)
    assert not list(tmp_path.rglob("variants.jsonl"))
    for path in tmp_path.rglob("*.json"):
        assert not any(row.text in path.read_text() for row in rows)


@pytest.mark.parametrize("damage", ["truncated", "modified", "missing_manifest", "quality"])
def test_attack_cache_rejects_damaged_disk_artifacts(tmp_path, damage):
    spec = ExperimentSpec.from_dict(
        {"output_dir": str(tmp_path), "evaluation": {"save_text": True}}
    )
    component = ComponentSpec("format_noise", {"ratio": 1})
    rows = [DatasetSample("human", 0), DatasetSample("ai generated", 1)]
    _, _, key = attack_samples(ExperimentRunner(spec, isolated=False), component, rows)
    path = tmp_path / "attacks" / key / "variants.jsonl"
    manifest_path = path.parent / "manifest.json"
    content = path.read_text().splitlines()
    if damage == "truncated":
        path.write_text(content[0] + "\n")
    elif damage == "modified":
        value = json.loads(content[1])
        value["sample"]["text"] = "changed"
        path.write_text(content[0] + "\n" + json.dumps(value) + "\n")
    elif damage == "missing_manifest":
        # 移走 manifest，不删除项目文件。
        manifest_path.rename(path.parent / "saved-manifest.json")
    else:
        value = json.loads(manifest_path.read_text())
        value["quality"] = []
        manifest_path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        attack_samples(ExperimentRunner(spec, isolated=False), component, rows)


@pytest.mark.parametrize("dependent", [False, True])
def test_attack_cache_tracks_model_artifact_changes(tmp_path, monkeypatch, dependent):
    from opendetectrl.experiments import tasks

    class Attacker:
        records = []

        def attack(self, texts):
            return [text + " changed" for text in texts]

    monkeypatch.setattr(tasks, "load_attacker", lambda *args, **kwargs: Attacker())
    model = tmp_path / "model"
    model.mkdir()
    config = model / "config.json"
    config.write_text('{"revision":"old"}')
    spec = ExperimentSpec(output_dir=str(tmp_path / "runs"))
    component = ComponentSpec(
        "mock_attack", {"model": str(model)} if not dependent else {}, target_dependent=dependent
    )
    target = ComponentSpec("mock_target", model=ModelSpec(str(model))) if dependent else None
    rows = [DatasetSample("human", 0), DatasetSample("machine", 1)]
    runner = ExperimentRunner(spec, isolated=False)
    _, _, before = attack_samples(
        runner,
        component,
        rows,
        target_identity="target" if dependent else None,
        target_component=target,
    )
    config.write_text('{"revision":"new"}')
    _, _, after = attack_samples(
        runner,
        component,
        rows,
        target_identity="target" if dependent else None,
        target_component=target,
    )
    assert before != after


def test_disk_attack_quality_matches_fresh_result(tmp_path):
    spec = ExperimentSpec.from_dict(
        {"output_dir": str(tmp_path), "evaluation": {"save_text": True}}
    )
    component = ComponentSpec("format_noise", {"ratio": 1})
    rows = [DatasetSample("human", 0), DatasetSample("ai", 1)]
    _, fresh_quality, _ = attack_samples(ExperimentRunner(spec, isolated=False), component, rows)
    _, loaded_quality, _ = attack_samples(ExperimentRunner(spec, isolated=False), component, rows)
    assert fresh_quality == loaded_quality and len(loaded_quality) == 1


@pytest.mark.parametrize(
    "response",
    [
        [],
        {"schema_version": True},
        {"schema_version": 1},
        {"schema_version": 1, "texts": ["changed"], "records": []},
        {"schema_version": 1, "texts": [""], "records": [{}]},
        {"schema_version": 1, "texts": ["changed"], "records": [{"api_key": "credential"}]},
    ],
)
def test_tool_response_requires_aligned_records(response):
    from opendetectrl.adapters.tool_worker import validate_response

    with pytest.raises(ValueError):
        validate_response("textattack", response, 1)


def test_tool_payload_cannot_override_operation():
    from opendetectrl.adapters.tool_worker import invoke_tool

    with pytest.raises(ValueError):
        invoke_tool("textattack", {"operation": "markllm", "texts": []}, sys.executable)


def test_attack_task_continues_after_one_failure(tmp_path):
    spec = ExperimentSpec.from_dict(
        {
            "task": "attack",
            "output_dir": str(tmp_path),
            "attackers": [
                {"name": "not_registered"},
                {"name": "format_noise", "kwargs": {"ratio": 1}},
            ],
        }
    )
    rows = [DatasetSample("human", 0), DatasetSample("ai", 1)]
    runner = ExperimentRunner(spec, isolated=False)
    result = runner.run({"test": rows})
    assert result["results"]["not_registered"]["status"] == "fail"
    assert result["results"]["format_noise"]["status"] == "pass"
    assert runner.store.get(runner.run_id)["state"] == "fail"


def training_fixture():
    return {
        split: [
            DatasetSample(
                f"{split}-{generator}-{label}",
                label,
                generator=generator,
                metadata={"source_id": f"{split}-{generator}"},
            )
            for generator in ("g1", "g2")
            for label in (0, 1)
        ]
        for split in ("train", "validation", "calibration", "test")
    }


@pytest.mark.parametrize("damage", ["partial", "empty", "leakage", "missing_class"])
def test_training_preparation_preserves_explicit_splits(damage):
    from opendetectrl.training.tasks import prepare_training_splits

    splits = training_fixture()
    if damage == "partial":
        splits.pop("calibration")
    elif damage == "empty":
        splits["validation"] = []
    elif damage == "leakage":
        splits["test"][0] = splits["train"][0]
    else:
        splits["calibration"] = [row for row in splits["calibration"] if row.label == 0]
    with pytest.raises(ValueError):
        prepare_training_splits(ExperimentSpec(), splits)


def test_incremental_stages_report_independent_test_metrics(tmp_path, monkeypatch):
    import opendetectrl.training.tasks as tasks

    spec = ExperimentSpec(
        task="incremental",
        output_dir=str(tmp_path),
        training=TrainingSpec(model=ModelSpec("initial", device="cpu", dtype="float32")),
        options={"stages": [["g1"], ["g2"]]},
    )
    splits = training_fixture()
    calls, evaluations = [], []

    class Trainer:
        def __init__(self, training, path, seed):
            self.training, self.path = training, path

        def train(self, provided):
            calls.append((self.training, provided))
            return {"status": "pass", "model_path": str(self.path / "detector")}

    def evaluate(current, provided, trained):
        evaluations.append(provided)
        assert all(s.text.startswith("calibration") for s in provided["calibration"])
        assert all(s.text.startswith("test") for s in provided["test"])
        return {
            "evaluation": {
                "trained_classifier": {
                    "status": "pass",
                    "overall": {"n_input": len(provided["test"])},
                }
            }
        }

    monkeypatch.setattr(tasks, "HFDetectorTrainer", Trainer)
    monkeypatch.setattr(tasks, "evaluate_checkpoint", evaluate)
    runner = ExperimentRunner(spec, isolated=False)
    result = tasks.run_training_task(runner, splits)["incremental"]
    assert len(calls) == len(evaluations) == 2
    assert result["stages"]["0"]["evaluation"]["trained_classifier"]["overall"]["n_input"] == 3
    assert calls[0][0].model.name == "initial"
    assert calls[1][0].model.name.endswith("stage_0/detector")
    assert calls[1][0].model.dtype == "float32"
    assert len(evaluations[0]["test"]) == 3 and len(evaluations[1]["test"]) == 4
    assert [s for s in evaluations[0]["test"] if s.label == 0] == [
        s for s in splits["test"] if s.label == 0
    ]
    assert len(splits["test"]) == 4


@pytest.mark.parametrize("task", ["fewshot", "attribution"])
def test_training_tasks_modify_only_intended_data(tmp_path, monkeypatch, task):
    import opendetectrl.training.tasks as tasks
    from dataclasses import replace

    spec = ExperimentSpec(
        task=task,
        output_dir=str(tmp_path),
        training=TrainingSpec(model=ModelSpec("initial", device="cpu")),
        options={"shots": 1},
    )
    if task == "attribution":
        spec = replace(
            spec, training=replace(spec.training, label2id={"human": 0, "g1": 1, "g2": 2})
        )
    splits = training_fixture()
    captured = []

    class Trainer:
        def __init__(self, *args):
            pass

        def train(self, provided):
            captured.append(provided)
            return {"status": "pass", "model_path": "mock"}

    monkeypatch.setattr(tasks, "HFDetectorTrainer", Trainer)
    monkeypatch.setattr(
        tasks, "evaluate_checkpoint", lambda *args: {"test_metrics": {"status": "pass"}}
    )
    result = tasks.run_training_task(ExperimentRunner(spec, isolated=False), splits)
    assert result["training"]["test_metrics"]["status"] == "pass"
    assert all(row.label in (0, 1) for row in splits["test"])
    if task == "fewshot":
        assert len(captured[0]["train"]) == 2
        assert (
            captured[0]["test"] == splits["test"]
            and captured[0]["calibration"] == splits["calibration"]
        )
    else:
        assert {row.label for row in captured[0]["test"]} == {0, 1, 2}


@pytest.mark.parametrize("ai_class_index", [0, 1])
def test_tiny_hf_training_and_checkpoint(tmp_path, ai_class_index):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    tokenizers = pytest.importorskip("tokenizers")
    from opendetectrl.training.trainer import HFDetectorTrainer, TrainedClassifier
    from opendetectrl.datasets.provenance import training_splits

    model_path = tmp_path / "initial"
    model = transformers.BertForSequenceClassification(
        transformers.BertConfig(
            vocab_size=8,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            num_labels=2,
        )
    )
    model.save_pretrained(model_path)
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"[PAD]": 0, "[UNK]": 1, "doc": 2, "human": 3, "ai": 4}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]"
    ).save_pretrained(model_path)
    rows = [
        DatasetSample(f"doc {i} {word}", label, metadata={"source_id": str(i)})
        for i in range(20)
        for label, word in ((0, "human"), (1, "ai"))
    ]
    splits = training_splits(
        rows, [DatasetSample("held out human", 0), DatasetSample("held out ai", 1)]
    )
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = HFDetectorTrainer(
            TrainingSpec(
                model=ModelSpec(str(model_path), device="cpu"),
                batch_size=8,
                label2id={"human": 1 - ai_class_index, "ai": ai_class_index},
                ai_class_index=ai_class_index,
            ),
            tmp_path / "trained",
        ).train(splits)
        classifier = TrainedClassifier(
            result["model_path"], ai_class_index=ai_class_index, device="cpu"
        )
        assert classifier.model.config.label2id["ai"] == ai_class_index
        assert classifier.predict_proba(["doc human", "doc ai"]).shape == (2, 2)
        assert result["manifest"]["test_used_for_training"] is False
        # 用真正训练过的 tiny 检查点验收校准产物到无标签推理的完整链路。
        from dataclasses import replace
        from opendetectrl.core.specs import EvaluationSpec

        component = ComponentSpec(
            "trained_classifier",
            {"model_path": result["model_path"], "ai_class_index": ai_class_index, "device": "cpu"},
        )
        spec = ExperimentSpec(
            task="calibrate",
            output_dir=str(tmp_path / "workflow"),
            detectors=[component],
            evaluation=EvaluationSpec(probability_calibration="logistic"),
        )
        calibrated = ExperimentRunner(spec, isolated=False).run(
            {"calibration": splits["calibration"]}
        )
        entry = calibrated["results"]["trained_classifier"]
        assert entry["status"] == "pass"
        detection_spec = replace(
            spec,
            task="detect",
            evaluation=replace(spec.evaluation, threshold_artifact=entry["threshold_artifact"]),
        )
        detected = ExperimentRunner(detection_spec, isolated=False).run({"test": splits["test"]})
        assert detected["results"]["trained_classifier"]["status"] == "pass"
        prediction_path = detected["results"]["trained_classifier"]["predictions_path"]
        predictions = json.loads(Path(prediction_path).read_text())["predictions"]
        scores = classifier.score([s.text for s in splits["test"]])
        assert len(predictions) == len(splits["test"])
        np.testing.assert_allclose([p["score"] for p in predictions], scores)
        assert [p["prediction"] for p in predictions] == [
            "ai" if score > entry["threshold"] else "human" for score in scores
        ]
    finally:
        torch.set_num_threads(original_threads)
