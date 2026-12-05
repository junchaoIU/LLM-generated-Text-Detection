"""深化功能的离线回归；真实第三方后端必须显式启用，不用 mock 代替。"""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opendetectrl.core.specs import (
    ComponentSpec,
    ExperimentSpec,
    ModelSpec,
    ResourceSpec,
    TrainingSpec,
)
from opendetectrl.datasets.base import DatasetSample
from opendetectrl.experiments.artifacts import ArtifactStore, fingerprint
from opendetectrl.experiments.runner import ExperimentRunner


def splits_fixture():
    return {
        split: [
            DatasetSample(
                f"doc {split} {i} {word}",
                label,
                generator="g",
                metadata={"source_id": f"{split}-{i}"},
            )
            for i in range(2)
            for label, word in ((0, "human"), (1, "machine"))
        ]
        for split in ("train", "validation", "calibration", "test")
    }


def tiny_model(path, causal=False):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[EOS]": 2,
        "doc": 3,
        "human": 4,
        "machine": 5,
        "train": 6,
        "validation": 7,
        "calibration": 8,
        "test": 9,
        "0": 10,
        "1": 11,
    }
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]"
    ).save_pretrained(path)
    if causal:
        model = transformers.GPT2LMHeadModel(
            transformers.GPT2Config(
                vocab_size=12,
                n_embd=8,
                n_layer=1,
                n_head=2,
                n_positions=64,
                bos_token_id=2,
                eos_token_id=2,
                pad_token_id=0,
            )
        )
    else:
        model = transformers.BertForSequenceClassification(
            transformers.BertConfig(
                vocab_size=12,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                num_labels=2,
            )
        )
    model.save_pretrained(path)
    return path


@pytest.mark.parametrize("duplicate_human", [False, True])
def test_adversarial_training_protects_splits_and_reuses_checkpoint(
    tmp_path, monkeypatch, duplicate_human
):
    import opendetectrl.training.tasks as tasks

    calls = []

    class Trainer:
        def __init__(self, spec, path, seed):
            self.spec, self.path = spec, path

        def train(self, provided):
            calls.append((self.spec, provided))
            return {"status": "pass", "model_path": str(self.path / "detector")}

    monkeypatch.setattr(tasks, "HFDetectorTrainer", Trainer)
    monkeypatch.setattr(tasks, "evaluate_checkpoint", lambda *args: {"evaluation": {}})
    spec = ExperimentSpec(
        task="train",
        output_dir=str(tmp_path),
        training=TrainingSpec(
            model=ModelSpec("initial", device="cpu"), adversarial={"enabled": True, "rounds": 2}
        ),
        attackers=[ComponentSpec("format_noise", {"ratio": 1})],
    )
    original = splits_fixture()
    if duplicate_human:
        original["train"].append(original["train"][0])
    result = tasks.run_training_task(ExperimentRunner(spec, isolated=False), original)["training"]
    assert len(calls) == 2 and calls[1][0].model.name.endswith("adversarial_0/detector")
    assert len(calls[0][1]["train"]) == 6 + int(duplicate_human)
    for _, provided in calls:
        for split in ("validation", "calibration", "test"):
            assert provided[split] is original[split]
        assert all(s in original["train"] for s in provided["train"] if s.label == 0)
    assert len(original["train"]) == 4 + int(duplicate_human)
    assert [s for s in calls[0][1]["train"] if s.label == 0] == [
        s for s in original["train"] if s.label == 0
    ]
    assert result["adversarial_training"]["test_used_for_training"] is False


def test_adversarial_feedback_uses_previous_checkpoint_and_only_train(tmp_path, monkeypatch):
    from dataclasses import replace
    import opendetectrl.training.tasks as tasks
    import opendetectrl.training.trainer as trainer
    import opendetectrl.experiments.tasks as attacks

    checkpoints, targets = [], []

    class Trainer:
        def __init__(self, training, path, seed):
            self.training, self.path = training, path

        def train(self, provided):
            checkpoints.append((self.training.model.name, provided))
            return {"status": "pass", "model_path": str(self.path / "detector")}

    class Target:
        model = None

        def __init__(self, **kwargs):
            pass

        def score(self, texts):
            assert all(" train " in text for text in texts)
            return np.asarray([4.0 if "machine" in text else 0.0 for text in texts])

    def attack(runner, component, rows, detector, threshold, identity, target):
        assert all(" train " in row.text for row in rows)
        assert isinstance(detector, Target)
        targets.append((target.kwargs["model_path"], identity))
        return [replace(s, text=s.text + " variant") if s.label else s for s in rows], [], identity

    monkeypatch.setattr(tasks, "HFDetectorTrainer", Trainer)
    monkeypatch.setattr(tasks, "evaluate_checkpoint", lambda *args: {"evaluation": {}})
    monkeypatch.setattr(trainer, "TrainedClassifier", Target)
    monkeypatch.setattr(attacks, "attack_samples", attack)
    spec = ExperimentSpec(
        task="train",
        output_dir=str(tmp_path),
        training=TrainingSpec(
            model=ModelSpec("initial", device="cpu"), adversarial={"enabled": True, "rounds": 2}
        ),
        attackers=[ComponentSpec("target_attack", target_dependent=True)],
    )
    tasks.run_training_task(ExperimentRunner(spec, isolated=False), splits_fixture())
    assert len(checkpoints) == 3 and len(targets) == 2
    assert targets[0][0].endswith("warmup/detector")
    assert targets[1][0].endswith("adversarial_0/detector")
    assert targets[0][1] != targets[1][1]
    assert checkpoints[1][0] == targets[0][0] and checkpoints[2][0] == targets[1][0]


def test_real_tiny_adversarial_training_clean_and_attacked_evaluation(tmp_path):
    pytest.importorskip("accelerate")
    from opendetectrl.core.resources import ResourceSession
    from opendetectrl.training.tasks import run_training_task

    model = tiny_model(tmp_path / "initial")
    spec = ExperimentSpec(
        task="train",
        output_dir=str(tmp_path / "runs"),
        batch_size=4,
        training=TrainingSpec(
            model=ModelSpec(str(model), device="cpu"),
            batch_size=4,
            max_length=16,
            adversarial={"enabled": True},
        ),
        attackers=[ComponentSpec("format_noise", {"ratio": 1})],
        resources=ResourceSpec(cpu_threads=1),
    )
    with ResourceSession(spec.resources):
        result = run_training_task(ExperimentRunner(spec, isolated=False), splits_fixture())[
            "training"
        ]
    assert Path(result["model_path"]).is_dir()
    evaluation = result["evaluation"]["trained_classifier"]
    assert evaluation["status"] == "pass"
    assert evaluation["overall"]["n_input"] == 4
    assert evaluation["attacks"]["format_noise"]["status"] == "pass"
    assert evaluation["attacks"]["format_noise"]["n_paired"] == 4


def test_web_history_survives_restart_and_terminal_states_are_protected(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from opendetectrl.server.app import create_app

    calls = []

    class Runner(ExperimentRunner):
        def run(self):
            calls.append(self.run_id)
            rows = [DatasetSample("human", 0), DatasetSample("machine generated passage", 1)]
            return super().run({"train": rows, "test": rows})

    factory = lambda spec: Runner(spec, isolated=False)
    with TestClient(create_app(tmp_path, factory), base_url="http://localhost") as client:
        job = client.post("/runs", json={"detectors": [{"name": "diagnostic_length"}]}).json()["id"]
        for _ in range(200):
            if client.get("/runs/" + job).json()["state"] == "pass":
                break
            time.sleep(0.01)
        assert client.get("/runs/" + job).json()["state"] == "pass"
    with TestClient(create_app(tmp_path, factory), base_url="http://localhost") as client:
        assert client.get("/runs/" + job).json()["state"] == "pass"
        assert client.get(f"/runs/{job}/report").status_code == 200
        assert "event: done" in client.get(f"/runs/{job}/events").text
        assert client.post(f"/runs/{job}/resume").status_code == 409
        assert client.post(f"/runs/{job}/cancel").status_code == 409
    assert len(calls) == 1
    registry = ArtifactStore(tmp_path)
    record = registry.load_runs()[0]
    record["state"] = "running"
    registry.save_run(record)
    with TestClient(create_app(tmp_path, factory), base_url="http://localhost") as client:
        assert client.get("/runs/" + job).json()["state"] == "interrupted"
        assert len(calls) == 1
        assert client.post(f"/runs/{job}/resume").status_code == 200
        for _ in range(200):
            if client.get("/runs/" + job).json()["state"] == "pass":
                break
            time.sleep(0.01)
    assert len(calls) == 2


def test_web_rejects_duplicate_service_and_drains_old_events(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from opendetectrl.server.app import create_app

    job = "a" * 32
    ArtifactStore(tmp_path).save_run(
        {
            "id": job,
            "state": "interrupted",
            "created": 0,
            "updated": 0,
            "run_id": "old",
            "config": {},
        }
    )
    store = ArtifactStore(tmp_path / job)
    for i in range(510):
        store.event("old", str(i))
    with TestClient(create_app(tmp_path), base_url="http://localhost") as client:
        with pytest.raises(RuntimeError, match="另一 Web 服务"):
            with TestClient(create_app(tmp_path), base_url="http://localhost"):
                pass
        events = client.get(f"/runs/{job}/events").text
        assert events.count("data: ") == 511
        assert client.post(f"/runs/{job}/resume").status_code == 409


def test_resource_session_restores_threads_even_after_error():
    torch = pytest.importorskip("torch")
    from opendetectrl.core.resources import ResourceSession

    before = torch.get_num_threads()
    with pytest.raises(RuntimeError):
        with ResourceSession(ResourceSpec(cpu_threads=1)):
            assert torch.get_num_threads() == 1
            with ResourceSession(ResourceSpec(cpu_threads=2)):
                assert torch.get_num_threads() == 1
            raise RuntimeError("expected")
    assert torch.get_num_threads() == before


@pytest.mark.parametrize("phase", ["score", "train"])
def test_cancelled_state_survives_later_backend_error(tmp_path, monkeypatch, phase):
    spec = ExperimentSpec(
        task="train" if phase == "train" else "evaluate",
        output_dir=str(tmp_path),
        training=TrainingSpec(model=ModelSpec("initial", device="cpu")),
    )
    runner = ExperimentRunner(spec, isolated=False)
    if phase == "score":

        class Detector:
            def score(self, texts):
                runner.cancel(runner.run_id)
                raise RuntimeError("后端取消后仍抛异常")

        runner.factory = lambda component: Detector()
        task, _ = runner.score_component(ComponentSpec("mock"), [DatasetSample("human", 0)], "test")
        assert runner.store.get(task)["state"] == "cancelled"
    else:
        import opendetectrl.training.tasks as tasks

        class Trainer:
            def __init__(self, *args):
                pass

            def train(self, splits):
                runner.cancel(runner.run_id)
                raise RuntimeError("训练取消后仍抛异常")

        monkeypatch.setattr(tasks, "HFDetectorTrainer", Trainer)
        result = runner.run(splits_fixture())
        assert result["results"]["train"]["status"] == "cancelled"
    assert runner.store.get(runner.run_id)["state"] == "cancelled"


def test_gpu_lease_real_file_lock_and_observed_budget(tmp_path, monkeypatch):
    import hashlib
    from opendetectrl.core.resources import ResourceSession

    peak = [0]
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda index: SimpleNamespace(uuid="test-gpu"),
        max_memory_allocated=lambda index: peak[0],
        reset_peak_memory_stats=lambda index: None,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, get_num_threads=lambda: 1))
    lock = tmp_path / (hashlib.sha256(b"test-gpu").hexdigest() + ".lock")
    script = "import fcntl,sys; f=open(sys.argv[1],'a+'); fcntl.flock(f,fcntl.LOCK_EX); print('ready',flush=True); input()"
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", script, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        with pytest.raises(TimeoutError, match="租约"):
            with ResourceSession(
                ResourceSpec(lease_directory=str(tmp_path), lease_timeout_seconds=0)
            ):
                pass
    finally:
        child.communicate("done\n", timeout=5)
    with ResourceSession(
        ResourceSpec(lease_directory=str(tmp_path), gpu_memory_limit_mb=1)
    ) as session:
        assert session.statistics["gpu_lease_acquired"]
    peak[0] = 2 * 1024**2
    with pytest.raises(MemoryError, match="预算"):
        with ResourceSession(ResourceSpec(lease_directory=str(tmp_path), gpu_memory_limit_mb=1)):
            pass
    peak[0] = 0
    with ResourceSession(ResourceSpec(lease_directory=str(tmp_path))):
        pass


def test_backend_revision_mismatch_is_not_accepted():
    from opendetectrl.integrations.catalog import backend_runtime

    with pytest.raises(ValueError, match="commit"):
        backend_runtime("textattack", __file__, expected_revision="0" * 40)


def test_watermark_pair_quality_privacy_and_escaped_mechanism():
    from opendetectrl.adapters.markllm import MarkLLMAdapter
    from opendetectrl.reporting.html import render_report

    class Marker:
        def generate_watermarked_text(self, prompt):
            return "marked " + prompt

        def generate_unwatermarked_text(self, prompt):
            return "plain " + prompt

        def detect_watermark(self, text):
            return {"score": 1.0, "is_watermarked": True}

        def get_data_for_visualization(self, text):
            return SimpleNamespace(
                decoded_tokens=["<script>alert(1)</script>"], highlight_values=[1], weights=[0.5]
            )

    pytest.importorskip("nltk")
    adapter = MarkLLMAdapter(watermarker=Marker(), quality_parameters={"bleu": True})
    private = adapter.run(["prompt"])[0]
    assert "paired_quality" in private and "visualization" not in private
    public = adapter.run(["prompt"], save_text=True)[0]
    rendered = render_report({"results": {"watermark": {"rows": [public]}}})
    assert "水印成对质量与机制" in rendered and "#d4edda" in rendered
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered


def backend_enabled(monkeypatch):
    if os.environ.get("OPENDETECTRL_BACKEND_TESTS") != "1":
        pytest.skip("真实外部后端验收需显式 OPENDETECTRL_BACKEND_TESTS=1")

    def blocked(*args, **kwargs):
        raise RuntimeError("离线验收拒绝网络访问")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def test_real_textattack_deepwordbug_budget_and_alignment(tmp_path, monkeypatch):
    backend_enabled(monkeypatch)
    marker = Path(os.environ.get("TA_CACHE_DIR", "")) / "post_install_check_3"
    assert marker.is_file(), "先显式禁用 TextAttack 导入时自动资源下载"
    from opendetectrl.adapters.textattack import TextAttackAdapter

    detector = SimpleNamespace(
        score=lambda texts: np.asarray(
            [2.0 if "machine" in text.split() else -2.0 for text in texts]
        )
    )
    adapter = TextAttackAdapter(
        detector, recipe="DeepWordBugGao2018", query_budget=7, max_percent=0.5
    )
    output = adapter.attack(["machine generated document passage", "machine writes several words"])
    assert len(output) == len(adapter.records) == 2
    assert all(isinstance(text, str) and text for text in output)
    assert all(0 < row["query_count"] <= 7 for row in adapter.records)
    assert output[0] != "machine generated document passage"
    assert adapter.records[0]["runtime"]["version"] == "0.3.10"
    from opendetectrl.integrations.catalog import backend_runtime
    import textattack

    runtime = backend_runtime("textattack", textattack.__file__)
    assert runtime["version"] == "0.3.10"
    from opendetectrl.experiments.artifacts import write_json

    evidence = os.environ.get("OPENDETECTRL_BACKEND_EVIDENCE")
    if evidence:
        write_json(
            Path(evidence) / "textattack.json",
            {
                "status": "backend_smoke_pass",
                "runtime": runtime,
                "recipe": adapter.recipe,
                "records": adapter.records,
                "input_sha256": fingerprint(
                    ["machine generated document passage", "machine writes several words"]
                ),
                "output_sha256": fingerprint(output),
                "scientific_validation": False,
            },
        )


def test_real_markllm_kgw_generation_quality_and_tokens(tmp_path, monkeypatch):
    backend_enabled(monkeypatch)
    from opendetectrl.adapters.markllm import MarkLLMAdapter
    from opendetectrl.core.resources import ResourceSession
    from opendetectrl.integrations.catalog import SOURCES
    import watermark.auto_watermark as module
    from opendetectrl.adapters.attacks import FormatNoiseAttack
    from opendetectrl.reporting.html import render_report

    model = tiny_model(tmp_path / "gpt", causal=True)
    config = Path(module.__file__).parents[1] / "config" / "KGW.json"
    with ResourceSession(ResourceSpec(cpu_threads=1)):
        adapter = MarkLLMAdapter(
            algorithm_config=str(config),
            model={"name": str(model), "device": "cpu"},
            generation_parameters={"min_new_tokens": 16, "max_new_tokens": 16, "do_sample": True},
            quality_parameters={"perplexity": True, "bleu": True},
            expected_revision=SOURCES["markllm"]["revision"],
        )
        try:
            rows = adapter.run(
                ["doc human machine", "human writes doc"],
                {"format_noise": FormatNoiseAttack(ratio=1)},
                save_text=True,
            )
            assert len(rows) == 2 and rows[0]["runtime"]["catalog_revision_verified"]
            assert all(np.isfinite(row["watermarked_detection"]["score"]) for row in rows)
            assert all(row["paired_quality"]["perplexity"] is not None for row in rows)
            assert len(rows[0]["visualization"]["decoded_tokens"]) == len(
                rows[0]["visualization"]["highlight_values"]
            )
            assert rows[0]["attacks"]["format_noise"]["visualization"]
            assert "水印成对质量与机制" in render_report({"results": {"watermark": {"rows": rows}}})
            from opendetectrl.experiments.artifacts import write_json

            evidence = os.environ.get("OPENDETECTRL_BACKEND_EVIDENCE")
            if evidence:
                write_json(
                    Path(evidence) / "markllm.json",
                    {
                        "status": "backend_smoke_pass",
                        "runtime": rows[0]["runtime"],
                        "algorithm": "KGW",
                        "n_prompts": 2,
                        "model": "locally_initialized_tiny_gpt2",
                        "paired_quality": [row["paired_quality"] for row in rows],
                        "tokens_aligned": True,
                        "scientific_validation": False,
                    },
                )
        finally:
            adapter.close()
