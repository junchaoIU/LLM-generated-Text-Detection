"""统一实验入口：隔离推理、事务恢复及固定校准协议。"""

import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from opendetectrl.core.specs import ExperimentSpec
from opendetectrl.datasets.provenance import audit_splits, manifest, sample_id, source_id, text_id
from opendetectrl.datasets.readers import load_samples, select_samples
from opendetectrl.evaluation.calibration import ProbabilityCalibrator
from opendetectrl.evaluation.diagnostics import (
    ScoreDiagnostics,
    classify_failure,
    device_statistics,
    dimension_report,
    invalid_report,
    model_runtime,
)
from opendetectrl.evaluation.evaluator import calibrate_threshold
from opendetectrl.evaluation.statistics import binary_report, bootstrap_auc
from .artifacts import ArtifactStore, capture_rng, fingerprint, restore_rng, write_json
from .config import reject_secrets
from .state import capture_detector_state, restore_detector_state


class CancelledError(RuntimeError):
    pass


class DiagnosticLengthDetector:
    """无网络演示与端到端测试，不属于科学检测基线。"""

    def __init__(self, seed=0, batch_size=32, max_attempts=10):
        self.seed, self.batch_size, self.max_attempts = seed, batch_size, max_attempts
        self.threshold = 0.5

    def score(self, texts):
        return np.asarray([len(text.split()) for text in texts], dtype=float)


def component_cache_identity(component):
    """缓存依赖当前本地快照及产物，不在缓存检查时下载模型。"""
    from opendetectrl.core.model_manager import ModelManager
    from opendetectrl.core.specs import ModelSpec
    from opendetectrl.detectors.presets import default_detector_kwargs

    kwargs = dict(default_detector_kwargs(component.name) or {})
    kwargs.update(component.kwargs)
    values = []
    if component.model:
        values.append(replace_model_local(component.model))

    def dependency_entries(options):
        for key, value in options.items():
            yield key, value
            if isinstance(value, dict):
                yield from dependency_entries(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        yield from dependency_entries(item)

    for key, value in dependency_entries(kwargs):
        if key in ("model", "instruct", "base") and isinstance(value, dict) and "name" in value:
            values.append(replace_model_local(ModelSpec(**value)))
        elif isinstance(value, str) and (
            key.endswith("_model")
            or key
            in (
                "model",
                "score_model",
                "scoring_model",
                "sampling_model",
                "reference_model",
                "observer",
                "performer",
                "instruct_model",
                "base_model",
                "observer_model",
                "performer_model",
                "tokenizer",
                "tokenizer_name",
                "tokenizer_path",
            )
            or any(
                word in key
                for word in ("model_name", "name_or_path", "model_path", "artifact", "checkpoint")
            )
        ):
            values.append(ModelSpec(value))
        elif isinstance(value, list) and "model_names" in key:
            values.extend(ModelSpec(v) for v in value if isinstance(v, str))
    identity = []
    for value in values:
        local = Path(value.name)
        try:
            path = local if local.exists() else Path(ModelManager().resolve(value))
        except Exception:
            identity.append({"name": value.name, "revision": value.revision, "available": False})
            continue
        record = {"path": str(path.resolve()), "revision": value.revision}
        if path.is_file():
            stat = path.stat()
            record.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            if path.suffix == ".json":
                record["content_sha256"] = fingerprint(path.read_text(encoding="utf-8"))
        else:
            record["metadata"] = {
                p.name: fingerprint(p.read_text(encoding="utf-8"))
                for p in path.glob("*.json")
                if p.stat().st_size < 10_000_000
            }
            record["files"] = {
                p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                for p in path.iterdir()
                if p.is_file()
            }
        identity.append(record)
    return identity


def replace_model_local(spec):
    from dataclasses import replace

    return replace(spec, local_files_only=True)


def implementation_digest():
    root = Path(__file__).parents[1]
    return fingerprint(
        {
            str(p.relative_to(root)): fingerprint(p.read_text(encoding="utf-8"))
            for p in sorted(root.rglob("*.py"))
        }
    )


class ExperimentRunner:
    def __init__(self, spec, detector_factory=None, isolated=True):
        self.spec = spec if isinstance(spec, ExperimentSpec) else ExperimentSpec.from_dict(spec)
        reject_secrets(self.spec.to_dict())
        self.store = ArtifactStore(self.spec.output_dir)
        self.factory = detector_factory
        self.isolated = isolated and detector_factory is None
        self.code_version = implementation_digest()
        self.run_id = fingerprint(
            {"config": self.spec.to_dict(), "implementation": self.code_version}
        )

    def cancel(self, task):
        self.store.update(task, "cancelled")

    def _load_detector(self, component):
        if self.factory is not None:
            return self.factory(component)
        if component.name == "diagnostic_length":
            return DiagnosticLengthDetector(
                self.spec.seed, self.spec.batch_size, self.spec.max_attempts
            )
        if component.name == "external":
            from opendetectrl.adapters.worker import ExternalDetector

            return ExternalDetector(
                **component.kwargs,
                batch_size=self.spec.batch_size,
                seed=self.spec.seed,
                max_attempts=self.spec.max_attempts,
            )
        if component.name == "trained_classifier":
            from opendetectrl.training.trainer import TrainedClassifier

            return TrainedClassifier(
                **component.kwargs, batch_size=self.spec.batch_size, seed=self.spec.seed
            )
        if component.name in ("irm", "s5", "multifeature", "language_moe"):
            from opendetectrl.adapters.native import load_native

            return load_native(component.name, component.kwargs, self.spec, component.model)
        from opendetectrl.integrations.catalog import EXTERNAL_METHODS, load_external

        if component.name in EXTERNAL_METHODS:
            return load_external(component.name, component.kwargs, self.spec)
        if ":" in component.name:
            backend, name = component.name.split(":", 1)
            from opendetectrl.adapters.worker import ExternalDetector

            options = dict(component.kwargs)
            python = options.pop("worker_python", None)
            return ExternalDetector(
                backend,
                name,
                options,
                python=python,
                expected_revision=options.pop("expected_revision", None),
                seed=self.spec.seed,
                batch_size=self.spec.batch_size,
                max_attempts=self.spec.max_attempts,
            )
        from opendetectrl import load_detector
        from opendetectrl.detectors.presets import default_detector_kwargs
        from opendetectrl.core.model_manager import ModelManager

        kwargs = default_detector_kwargs(component.name)
        if kwargs is None:
            if not component.kwargs:
                raise FileNotFoundError("此方法需要检查点或拟合数据，请显式配置 kwargs")
            kwargs = {}
        kwargs.update(component.kwargs)
        kwargs.update(
            seed=self.spec.seed,
            batch_size=self.spec.batch_size,
            max_attempts=self.spec.max_attempts,
        )
        if component.model is not None:
            manager = ModelManager()
            if component.name in (
                "hf_classifier",
                "deberta_classifier",
                "roberta_openai",
                "roberta_large_openai",
            ):
                from opendetectrl.training.trainer import TrainedClassifier

                if "ai_class_index" not in component.kwargs:
                    raise FileNotFoundError(
                        "显式分类检查点需要明确的 ai_class_index，不能猜测标签方向"
                    )
                return TrainedClassifier(
                    manager.resolve(component.model),
                    ai_class_index=component.kwargs["ai_class_index"],
                    batch_size=self.spec.batch_size,
                    seed=self.spec.seed,
                    device=component.model.device,
                )
            source = manager.source(component.model)
            kwargs.pop("model_name", None)
            if component.name == "fast_detect_gpt":
                kwargs["scoring_model"] = source
                kwargs["scoring_model_name"] = source.model_name_or_path
                sampling_name = component.kwargs.get("sampling_model_name")
                if sampling_name is None or sampling_name == component.model.name:
                    sampling = source
                else:
                    from dataclasses import replace

                    reference_spec = replace(component.model, name=sampling_name, revision=None)
                    sampling = manager.source(reference_spec)
                kwargs["sampling_model"] = sampling
                kwargs["sampling_model_name"] = sampling.model_name_or_path
            else:
                kwargs["model"] = source
        return load_detector(component.name, **kwargs)

    def _check_cancel(self, task, start):
        state = self.store.get(task)
        run_state = self.store.get(self.run_id)
        if (state and state["state"] == "cancelled") or (
            run_state and run_state["state"] == "cancelled"
        ):
            raise CancelledError("任务已取消")
        timeout = self.spec.evaluation.timeout_seconds
        if timeout is not None and time.monotonic() - start > timeout:
            raise TimeoutError("任务超时")

    def _score(self, component, samples, split, task):
        from opendetectrl.core.resources import ResourceSession

        start = time.monotonic()
        session = ResourceSession(self.spec.resources, lambda: self._check_cancel(task, start))
        try:
            with session as active:
                result = self._score_managed(component, samples, split, task)
                session.statistics = active.statistics
                return result
        except CancelledError:
            self.store.update(task, "cancelled", {"stage": "resources"})
        except Exception as error:
            self.store.update(task, "fail", classify_failure(error, "resources"))
        finally:
            write_json(self.store.root / task / "resources.json", session.statistics)
        return self.store.checkpoint(task)

    def _score_managed(self, component, samples, split, task):
        state = self.store.get(task)
        if state and state["state"] in ("pass", "cancelled"):
            return self.store.checkpoint(task)
        start, stage = time.monotonic(), "load_model"
        detector, observer = None, None
        torch = sys.modules.get("torch")
        previous_deterministic = (
            torch.are_deterministic_algorithms_enabled() if torch is not None else None
        )
        previous_warn_only = (
            torch.is_deterministic_algorithms_warn_only_enabled()
            if torch is not None and hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
            else False
        )
        self.store.update(task, "running", {"component": component.name, "split": split})
        try:
            self._check_cancel(task, start)
            detector = self._load_detector(component)
            runtime = model_runtime(detector)
            observer = ScoreDiagnostics(detector)
            prior = self.store.checkpoint(task)
            runtime_key = fingerprint(runtime)
            if prior and prior.get("extra", {}).get("runtime_key") != runtime_key:
                raise ValueError("已加载模型运行配置与断点不一致")
            torch = sys.modules.get("torch")
            if torch is not None:
                if self.spec.evaluation.deterministic:
                    torch.use_deterministic_algorithms(True)
            if prior:
                restore_detector_state(detector, prior.get("extra", {}).get("detector_state", {}))
                restore_rng(prior["rng"])
                offset = prior["offset"]
            else:
                random.seed(self.spec.seed)
                np.random.seed(self.spec.seed)
                if torch is not None:
                    torch.manual_seed(self.spec.seed)
                offset = 0
            stage = "score_" + split
            write_json(
                self.store.root / task / "runtime.json",
                {
                    "models": runtime,
                    "deterministic_requested": self.spec.evaluation.deterministic,
                    "bitwise_reproducibility_verified": False,
                    "implementation": self.code_version,
                },
            )
            # 跳过旧 wrapper 的重复设种子，仍调用原算法；不修改旧类代码。
            old_scoring = getattr(detector, "_scoring", False)
            detector._scoring = True
            try:
                for position in range(offset, len(samples), self.spec.batch_size):
                    self._check_cancel(task, start)
                    batch = samples[position : position + self.spec.batch_size]
                    observer.begin(batch)
                    values = (
                        detector.score_records(batch)
                        if hasattr(detector, "score_records")
                        else detector.score([s.text for s in batch])
                    )
                    from opendetectrl.core.resources import check_resources

                    check_resources()
                    scores = np.asarray(values, dtype=float)
                    if scores.shape != (len(batch),):
                        raise ValueError("score 必须返回与输入等长的一维数组")
                    rows = []
                    for index, (sample, score) in enumerate(zip(batch, scores), position):
                        valid = bool(np.isfinite(score))
                        reason = observer.invalid_reason(index - position, score)
                        row = {
                            "index": index,
                            "id": sample_id(sample),
                            "source_id": source_id(sample),
                            "text_sha256": text_id(sample.text),
                            "label": sample.label,
                            "language": sample.language,
                            "domain": sample.domain,
                            "generator": sample.generator,
                            "split": split,
                            "score": float(score) if valid else None,
                            "valid": valid,
                            "invalid_reason": reason,
                            "diagnostic_stage": observer.stage,
                            "observed_token_count": observer.token_counts.get(sample.text),
                            "perturbation_fills": observer.fill_counts.get(index - position),
                            "upstream_reason_known": valid
                            or reason in ("short_input", "mask_fill_failed"),
                        }
                        if self.spec.evaluation.save_text:
                            row["text"] = sample.text
                        rows.append(row)
                    detector_state = capture_detector_state(detector)
                    self.store.commit_batch(
                        task,
                        rows,
                        position + len(batch),
                        capture_rng(),
                        {"runtime_key": runtime_key, "detector_state": detector_state},
                    )
                    self.store.event(task, f"{stage}: {position + len(batch)}/{len(samples)}")
                    self.store.publish_scores(task)
            finally:
                detector._scoring = old_scoring
            self._check_cancel(task, start)
            elapsed = time.monotonic() - start
            self.store.update(
                task,
                "pass",
                {
                    "n_input": len(samples),
                    "elapsed_sec": elapsed,
                    "samples_per_second": len(samples) / elapsed,
                    "model_runtime": runtime,
                    "backend_runtime": getattr(detector, "runtime", None),
                    **device_statistics(),
                },
            )
            return self.store.checkpoint(task)
        except CancelledError:
            self.store.update(task, "cancelled", {"stage": stage})
        except Exception as error:
            if any(
                (self.store.get(key) or {}).get("state") == "cancelled"
                for key in (task, self.run_id)
            ):
                self.store.update(task, "cancelled", {"stage": stage})
            else:
                detail = classify_failure(error, observer.stage if observer is not None else stage)
                state = (
                    "needs_setup"
                    if detail["reason"]
                    in ("missing_dependency", "missing_artifact", "authorization_required")
                    else "fail"
                )
                self.store.update(task, state, detail)
        finally:
            if observer is not None:
                observer.close()
            if torch is not None and previous_deterministic is not None:
                torch.use_deterministic_algorithms(
                    previous_deterministic, warn_only=previous_warn_only
                )
            if detector is not None and self.factory is None:
                from opendetectrl.core.resources import release_detector

                release_detector(detector)
            del detector
        return self.store.checkpoint(task)

    def score_component(self, component, samples, split, resume=False):
        task = fingerprint(
            {
                "kind": "raw_scores",
                "resources": asdict(self.spec.resources),
                "implementation": self.code_version,
                "seed": self.spec.seed,
                "batch_size": self.spec.batch_size,
                "max_attempts": self.spec.max_attempts,
                "deterministic": self.spec.evaluation.deterministic,
                "save_text": self.spec.evaluation.save_text,
                "component": asdict(component),
                "split": split,
                "input": manifest(samples),
                "model_identity": component_cache_identity(component),
                "environment": {
                    "python": sys.version,
                    "model_cache": os.getenv("OPENDTRL_MODEL_CACHE"),
                    "proxy": os.getenv("OPENDTRL_PROXY_MODEL"),
                },
            }
        )
        current = self.store.get(task)
        if current and current["state"] == "cancelled":
            if not resume:
                prior = self.store.checkpoint(task)
                values = (
                    [r["score"] if r["valid"] else np.nan for r in prior["rows"]] if prior else []
                )
                return task, np.asarray(values, dtype=float)
            self.store.update(task, "pending", {"component": component.name, "split": split})
        if self.isolated:
            if not self.store.get(task) or self.store.get(task)["state"] != "pass":
                from .workers import invoke_worker

                self.store.update(task, "running", {"component": component.name, "split": split})
                invoke_worker(
                    {
                        "schema_version": 1,
                        "config": self.spec.to_dict(),
                        "component": asdict(component),
                        "samples": [s.to_dict() for s in samples],
                        "split": split,
                        "task": task,
                        "run_id": self.run_id,
                        "implementation": self.code_version,
                    },
                    self.store,
                    task,
                    self.spec.evaluation.timeout_seconds,
                )
        else:
            self._score(component, samples, split, task)
        checkpoint = self.store.checkpoint(task)
        rows = checkpoint["rows"] if checkpoint else []
        scores = np.asarray([r["score"] if r["valid"] else np.nan for r in rows], dtype=float)
        return task, scores

    def _splits(self, provided=None):
        if provided is not None:
            return {key: list(value) for key, value in provided.items()}
        names = {} if self.spec.task == "calibrate" else {"test": self.spec.data.test_split}
        if self.spec.task not in ("detect", "attack", "build", "watermark"):
            names["train"] = self.spec.data.train_split
        if self.spec.data.calibration_split:
            names["calibration"] = self.spec.data.calibration_split
        if self.spec.data.validation_split:
            names["validation"] = self.spec.data.validation_split
        return {
            name: select_samples(
                self.spec.data,
                load_samples(self.spec.data, split, allow_unlabeled=self.spec.task == "detect"),
                self.spec.seed,
            )
            for name, split in names.items()
        }

    def run(self, samples=None, resume=True):
        try:
            return self._run(samples, resume)
        except Exception as error:
            current = self.store.get(self.run_id)
            if not current or current["state"] != "cancelled":
                self.store.update(self.run_id, "fail", classify_failure(error, "run_setup"))
            raise

    def _run(self, samples=None, resume=True):
        from opendetectrl.reporting.html import render_report

        if resume:
            self.store.update(self.run_id, "running", {"task": self.spec.task})
        splits = self._splits(samples)
        result = {
            "schema_version": 1,
            "run_id": self.run_id,
            "task": self.spec.task,
            "config": self.spec.to_dict(),
            "implementation": self.code_version,
            "datasets": {name: manifest(rows) for name, rows in splits.items()},
            "data_audit": audit_splits(splits, self.spec.data.group_key),
            "results": {},
        }
        write_json(self.store.root / self.run_id / "manifest.json", result)
        if self.spec.task in (
            "build",
            "attack",
            "train",
            "attribution",
            "fewshot",
            "incremental",
            "watermark",
        ):
            if self.isolated:
                from .workers import invoke_worker

                self.store.update(self.run_id, "running", {"task": self.spec.task})
                invoke_worker(
                    {
                        "schema_version": 1,
                        "mode": "task",
                        "config": self.spec.to_dict(),
                        "splits": {
                            name: [s.to_dict() for s in rows] for name, rows in splits.items()
                        },
                        "run_id": self.run_id,
                        "implementation": self.code_version,
                    },
                    self.store,
                    self.run_id,
                    self.spec.evaluation.timeout_seconds,
                )
                import json

                output = self.store.root / self.run_id / "report.json"
                if output.is_file() and self.store.get(self.run_id)["state"] == "pass":
                    return json.loads(output.read_text(encoding="utf-8"))
                state = self.store.get(self.run_id)
                result["results"] = {
                    self.spec.task: {"status": state["state"], "detail": state["detail"]}
                }
            else:
                from .tasks import execute_task

                result["results"] = execute_task(self, splits)
        else:
            test = splits.get("test", [])
            if not test and self.spec.task != "calibrate":
                raise ValueError("test 数据不能为空")
            if not self.spec.detectors:
                raise ValueError("请显式选择至少一个检测器，不能将空实验视为成功")
            for component in self.spec.detectors:
                entry = {}
                result["results"][component.name] = entry
                try:
                    if self.spec.task == "detect":
                        threshold = self.spec.evaluation.fixed_threshold
                        if self.spec.evaluation.threshold_artifact:
                            import json

                            artifact = json.loads(
                                Path(self.spec.evaluation.threshold_artifact).read_text(
                                    encoding="utf-8"
                                )
                            )
                            if artifact["component"] != asdict(component) or artifact[
                                "model_identity"
                            ] != component_cache_identity(component):
                                raise ValueError("阈值产物与当前检测器或模型不一致")
                            kind = artifact.get("threshold_kind")
                            threshold = (
                                float("inf")
                                if kind == "positive_infinity"
                                else -float("inf")
                                if kind == "negative_infinity"
                                else artifact["threshold"]
                            )
                        task, scores = self.score_component(component, test, "test", resume=resume)
                        state = self.store.get(task)["state"]
                        entry.update(status=state, task_id=task)
                        if state == "pass":
                            predictions = [
                                {
                                    "id": sample_id(sample),
                                    "prediction": "unknown"
                                    if not np.isfinite(score)
                                    else "ai"
                                    if score > threshold
                                    else "human",
                                    "score": float(score) if np.isfinite(score) else None,
                                }
                                for sample, score in zip(test, scores)
                            ]
                            output = (
                                self.store.root
                                / self.run_id
                                / (component.name.replace(":", "_") + "_predictions.json")
                            )
                            write_json(output, {"threshold": threshold, "predictions": predictions})
                            entry["predictions_path"] = str(output)
                        continue
                    calibration_name = "calibration" if "calibration" in splits else "train"
                    calibration = splits.get(calibration_name, [])
                    if not calibration:
                        raise ValueError("评估必须提供非 test 校准集")
                    cal_task, cal_scores = self.score_component(
                        component, calibration, calibration_name, resume=resume
                    )
                    if self.store.get(cal_task)["state"] != "pass":
                        entry.update(
                            status=self.store.get(cal_task)["state"],
                            detail=self.store.get(cal_task)["detail"],
                        )
                        continue
                    labels = [s.label for s in calibration]
                    if self.spec.task == "calibrate":
                        threshold = calibrate_threshold(
                            cal_scores, labels, self.spec.evaluation.threshold_method
                        )
                        artifact_path = (
                            self.store.root
                            / self.run_id
                            / (component.name.replace(":", "_") + "_threshold.json")
                        )
                        write_json(
                            artifact_path,
                            {
                                "schema_version": 1,
                                "component": asdict(component),
                                "model_identity": component_cache_identity(component),
                                "threshold": threshold,
                                "threshold_kind": "positive_infinity"
                                if threshold == float("inf")
                                else "negative_infinity"
                                if threshold == -float("inf")
                                else "finite",
                                "calibration_split": calibration_name,
                                "input": manifest(calibration),
                            },
                        )
                        entry.update(
                            status="pass",
                            threshold=threshold,
                            calibration_task=cal_task,
                            threshold_artifact=str(artifact_path),
                        )
                        if self.spec.evaluation.probability_calibration:
                            calibrator = ProbabilityCalibrator(
                                self.spec.evaluation.probability_calibration
                            ).fit(cal_scores, labels, calibration_name)
                            calibrator.save(
                                self.store.root
                                / self.run_id
                                / (component.name + "_calibrator.json")
                            )
                        continue
                    test_task, scores = self.score_component(component, test, "test", resume=resume)
                    if self.store.get(test_task)["state"] != "pass":
                        entry.update(
                            status=self.store.get(test_task)["state"],
                            detail=self.store.get(test_task)["detail"],
                        )
                        continue
                    threshold = calibrate_threshold(
                        cal_scores, labels, self.spec.evaluation.threshold_method
                    )
                    thresholds = {
                        fpr: calibrate_threshold(cal_scores, labels, f"fpr_{fpr}")
                        for fpr in self.spec.evaluation.target_fprs
                    }
                    probabilities = None
                    if self.spec.evaluation.probability_calibration:
                        calibrator = ProbabilityCalibrator(
                            self.spec.evaluation.probability_calibration
                        ).fit(cal_scores, labels, calibration_name)
                        probabilities = calibrator.predict(scores)
                        calibrator.save(
                            self.store.root / self.run_id / (component.name + "_calibrator.json")
                        )
                    entry.update(
                        status="pass",
                        threshold=threshold,
                        score_task=test_task,
                        calibration_task=cal_task,
                        overall=binary_report(
                            [s.label for s in test], scores, threshold, thresholds, probabilities
                        ),
                        dimensions=dimension_report(
                            test, scores, threshold, self.spec.evaluation.dimensions
                        ),
                        diagnostics={
                            "calibration": invalid_report(
                                calibration, self.store.checkpoint(cal_task)["rows"]
                            ),
                            "test": invalid_report(test, self.store.checkpoint(test_task)["rows"]),
                        },
                        validation_status="unverified"
                        if component.name != "diagnostic_length"
                        else "diagnostic_only",
                    )
                    if self.spec.evaluation.bootstrap_iterations:
                        entry["auroc_ci"] = bootstrap_auc(
                            [s.label for s in test],
                            scores,
                            self.spec.evaluation.bootstrap_iterations,
                            self.spec.seed,
                            self.spec.evaluation.bootstrap_mode,
                            [source_id(s, self.spec.data.group_key) for s in test],
                        )
                    if self.spec.attackers:
                        from .tasks import evaluate_attacks

                        entry["attacks"] = evaluate_attacks(
                            self, component, test, scores, threshold, thresholds
                        )
                except Exception as error:
                    entry.update(status="fail", detail=classify_failure(error, "evaluation"))
        write_json(self.store.root / self.run_id / "report.json", result)
        (self.store.root / self.run_id / "report.html").write_text(
            render_report(result), encoding="utf-8"
        )
        current = self.store.get(self.run_id)
        if not current or current["state"] != "cancelled":
            failed = any(
                v.get("status") in ("fail", "needs_setup") for v in result["results"].values()
            )
            self.store.update(self.run_id, "fail" if failed else "pass")
        return result
