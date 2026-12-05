"""数据构建、攻击、水印与训练任务，复用实验制品及错误协议。"""

import inspect
import random
import time
from dataclasses import asdict, replace

import numpy as np

from opendetectrl.datasets.provenance import manifest, sample_id, source_id
from opendetectrl.evaluation.diagnostics import classify_failure
from opendetectrl.evaluation.quality import text_quality
from opendetectrl.evaluation.robustness import _attack_success_rate
from opendetectrl.evaluation.statistics import binary_report
from .artifacts import canonical, fingerprint, write_json, write_jsonl


def load_attacker(runner, component, detector=None, threshold=0.5, target_component=None):
    from opendetectrl.adapters.attacks import FormatNoiseAttack, HumanizeAttack, SpanMaskFillAttack

    kwargs = dict(component.kwargs)
    if component.name == "textattack":
        if detector is None and not (kwargs.get("worker_python") and target_component):
            raise ValueError("TextAttack 需要目标检测器和非 test 校准阈值")
        from opendetectrl.adapters.textattack import TextAttackAdapter

        return TextAttackAdapter(
            detector,
            threshold,
            seed=runner.spec.seed,
            target_config=asdict(target_component) if target_component else None,
            experiment_config=runner.spec.to_dict(),
            **kwargs,
        )
    if component.name == "format_noise":
        return FormatNoiseAttack(seed=runner.spec.seed, **kwargs)
    if component.name == "span_mask_fill":
        return SpanMaskFillAttack(
            seed=runner.spec.seed, max_attempts=runner.spec.max_attempts, **kwargs
        )
    if component.name == "humanize":
        from opendetectrl.datasets.builder import generator_from_options

        return HumanizeAttack(
            generator_from_options(kwargs),
            kwargs.get("prompt_template", "Rewrite naturally:\n{text}"),
        )
    from opendetectrl.core.registry import ATTACKERS

    cls = ATTACKERS.get(component.name)
    if "seed" in inspect.signature(cls).parameters:
        kwargs.setdefault("seed", runner.spec.seed)
    return cls(**kwargs)


def attack_samples(
    runner,
    component,
    samples,
    detector=None,
    threshold=0.5,
    target_identity=None,
    target_component=None,
):
    target_dependent = component.target_dependent or component.name == "textattack"
    if target_dependent and not target_identity:
        raise ValueError("目标依赖攻击必须包含目标身份")
    from .runner import component_cache_identity

    key = fingerprint(
        {
            "cache_schema": 2,
            "save_text": runner.spec.evaluation.save_text,
            "attack_models": component_cache_identity(component),
            "target_models": component_cache_identity(target_component)
            if target_dependent and target_component
            else None,
            "input": manifest(samples),
            "attack": asdict(component),
            "seed": runner.spec.seed,
            "target": target_identity if target_dependent else None,
            "threshold": threshold if target_dependent else None,
            "code": runner.code_version,
        }
    )
    if not hasattr(runner, "_attack_cache"):
        runner._attack_cache = {}
    if key in runner._attack_cache:
        return runner._attack_cache[key]
    path = runner.store.root / "attacks" / key / "variants.jsonl"
    if runner.spec.evaluation.save_text and path.is_file():
        import json
        from opendetectrl.datasets.base import DatasetSample

        metadata_path = path.parent / "manifest.json"
        if not metadata_path.is_file():
            raise ValueError("攻击缓存缺少 manifest，不能复用未完成产物")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if (
            metadata.get("attack_key") != key
            or metadata.get("input") != manifest(samples)
            or len(rows) != len(samples)
        ):
            raise ValueError("攻击缓存身份或输入数量不一致")
        if metadata.get("variants_sha256") != fingerprint(rows):
            raise ValueError("攻击缓存完整性验证失败")
        transformed = [DatasetSample.from_dict(row["sample"]) for row in rows]
        quality = [row["quality"] for row in rows if row.get("quality")]
        if metadata.get("output") != manifest(transformed) or metadata.get("quality") != quality:
            raise ValueError("攻击缓存输出或质量记录未对齐")
        for original, changed in zip(samples, transformed):
            if changed.label != original.label or (original.label == 0 and changed != original):
                raise ValueError("攻击缓存改变了标签或 human 参考样本")
        runner._attack_cache[key] = (transformed, quality, key)
        return transformed, quality, key
    attacker = load_attacker(runner, component, detector, threshold, target_component)
    indices = [i for i, sample in enumerate(samples) if sample.label == 1]
    random.seed(runner.spec.seed)
    np.random.seed(runner.spec.seed)
    start = time.monotonic()
    outputs = attacker.attack([samples[i].text for i in indices])
    if len(outputs) != len(indices) or any(
        not isinstance(text, str) or not text for text in outputs
    ):
        raise ValueError("攻击结果为空或未与输入对齐")
    variants, quality = list(samples), []
    for position, text in zip(indices, outputs):
        sample = samples[position]
        metadata = dict(
            sample.metadata, base_id=sample_id(sample), source_id=source_id(sample), attack_key=key
        )
        variants[position] = replace(
            sample,
            text=text,
            attack_type="adversarial",
            attack_strategy=component.name,
            metadata=metadata,
        )
        quality.append(dict(index=position, **text_quality(sample.text, text)))
    records = []
    if runner.spec.evaluation.save_text:
        by_index = {q["index"]: q for q in quality}
        records = [
            {"sample": sample.to_dict(), "quality": by_index.get(i, {})}
            for i, sample in enumerate(variants)
        ]
        write_jsonl(path, records)
    write_json(
        path.parent / "manifest.json",
        {
            "attack_key": key,
            "variants_sha256": fingerprint(records) if records else None,
            "input": manifest(samples),
            "output": manifest(variants),
            "target_dependent": target_dependent,
            "target": target_identity,
            "elapsed_sec": time.monotonic() - start,
            "quality": quality,
            "attack_records": getattr(attacker, "records", []),
            "content_saved": runner.spec.evaluation.save_text,
        },
    )
    runner._attack_cache[key] = (variants, quality, key)
    return variants, quality, key


def evaluate_attacks(runner, detector_component, test, base_scores, threshold, thresholds):
    result = {}
    for component in runner.spec.attackers:
        try:
            dependent = component.name == "textattack" or component.target_dependent
            detector = (
                runner._load_detector(detector_component)
                if dependent and not component.kwargs.get("worker_python")
                else None
            )
            target = fingerprint(asdict(detector_component)) if dependent else None
            variants, quality, key = attack_samples(
                runner, component, test, detector, threshold, target, detector_component
            )
            del detector
            task, scores = runner.score_component(
                detector_component, variants, "test_attack_" + component.name
            )
            if runner.store.get(task)["state"] != "pass":
                result[component.name] = {
                    "status": runner.store.get(task)["state"],
                    "detail": runner.store.get(task)["detail"],
                }
                continue
            labels = np.asarray([s.label for s in test])
            paired = np.isfinite(base_scores) & np.isfinite(scores)
            entry = {
                "status": "pass",
                "attack_key": key,
                "score_task": task,
                "quality": quality,
                "overall": binary_report(labels, scores, threshold, thresholds),
                "n_paired": int(paired.sum()),
                "asr": _attack_success_rate(base_scores, scores, labels, threshold),
            }
            denominator = paired & (labels == 1) & (base_scores > threshold)
            entry["asr_denominator"] = int(denominator.sum())
            if len(np.unique(labels[paired])) == 2:
                from sklearn.metrics import roc_auc_score

                entry["auroc_drop"] = float(
                    roc_auc_score(labels[paired], base_scores[paired])
                    - roc_auc_score(labels[paired], scores[paired])
                )
            result[component.name] = entry
        except Exception as error:
            detail = classify_failure(error, "attack")
            result[component.name] = {
                "status": "needs_setup" if detail["reason"] == "missing_dependency" else "fail",
                "detail": detail,
            }
    return result


def fit_feature_model(runner, splits):
    from sklearn.linear_model import LogisticRegression
    from opendetectrl.core.specs import ComponentSpec
    from opendetectrl.adapters.native import S5Detector
    from opendetectrl.core.model_manager import ModelManager

    kind = runner.spec.options.get("feature_kind", "multifeature")
    train = splits["train"]
    if kind == "s5":
        if runner.spec.training.model is None:
            raise FileNotFoundError("S5 特征训练需要 ModelSpec")
        source = ModelManager().source(runner.spec.training.model)
        features = S5Detector(source, [0] * 5).features([s.text for s in train])
        components = []
    else:
        components = runner.spec.options.get("feature_detectors", [])
        if not components:
            raise ValueError("多特征训练需要 feature_detectors")
        columns = []
        for value in components:
            task, scores = runner.score_component(ComponentSpec(**value), train, "train_features")
            if runner.store.get(task)["state"] != "pass":
                raise ValueError("特征检测器运行失败")
            columns.append(scores)
        features = np.asarray(columns).T
    valid = np.isfinite(features).all(axis=1)
    labels = np.asarray([s.label for s in train])
    if len(np.unique(labels[valid])) != 2:
        raise ValueError("特征拟合需要两类有效样本")
    classifier = LogisticRegression(random_state=runner.spec.seed).fit(
        features[valid], labels[valid]
    )
    path = runner.store.root / runner.run_id / "feature_classifier.json"
    write_json(
        path,
        {
            "schema_version": 1,
            "fit_split": "train",
            "kind": kind,
            "detectors": components,
            "coefficients": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
            "input": manifest(train),
            "n_valid": int(valid.sum()),
            "n_filtered": int((~valid).sum()),
        },
    )
    return {
        "features": {"status": "pass", "artifact": str(path), "validation_status": "unverified"}
    }


def execute_task(runner, splits):
    from opendetectrl.core.resources import ResourceSession
    from .runner import CancelledError

    start = time.monotonic()
    session = ResourceSession(
        runner.spec.resources, lambda: runner._check_cancel(runner.run_id, start)
    )
    try:
        with session:
            return _execute_task(runner, splits)
    except CancelledError:
        runner.store.update(runner.run_id, "cancelled", {"stage": "resources"})
        return {runner.spec.task: {"status": "cancelled"}}
    except Exception as error:
        detail = classify_failure(error, "resources")
        runner.store.update(runner.run_id, "fail", detail)
        return {runner.spec.task: {"status": "fail", "detail": detail}}
    finally:
        write_json(runner.store.root / runner.run_id / "resources.json", session.statistics)


def _execute_task(runner, splits):
    spec = runner.spec
    task = runner.run_id
    runner.store.update(task, "running", {"task": spec.task})
    try:
        if spec.task == "build":
            from opendetectrl.datasets.builder import DatasetBuilder, generator_from_options

            builder = DatasetBuilder(
                generator_from_options(spec.options),
                spec.options.get("prompt_template", "Write based on: {text}"),
                spec.options.get("max_samples", 100),
            )
            rows = builder.build(splits["test"])
            path = runner.store.root / runner.run_id / "dataset.jsonl"
            if spec.evaluation.save_text:
                path.write_text(
                    "\n".join(canonical(s.to_dict()) for s in rows) + "\n", encoding="utf-8"
                )
            result = {
                "build": {
                    "status": "pass",
                    "manifest": manifest(rows),
                    "content_saved": spec.evaluation.save_text,
                    "path": str(path) if spec.evaluation.save_text else None,
                }
            }
        elif spec.task == "attack":
            result = {}
            if not spec.attackers:
                raise ValueError("攻击任务必须选择至少一个攻击器")
            for component in spec.attackers:
                try:
                    rows, quality, key = attack_samples(runner, component, splits["test"])
                    result[component.name] = {
                        "status": "pass",
                        "attack_key": key,
                        "manifest": manifest(rows),
                        "quality": quality,
                    }
                except Exception as error:
                    detail = classify_failure(error, "attack")
                    state = (
                        "needs_setup"
                        if detail["reason"]
                        in ("missing_dependency", "missing_artifact", "authorization_required")
                        else "fail"
                    )
                    result[component.name] = {"status": state, "detail": detail}
        elif spec.task == "watermark":
            from opendetectrl.adapters.markllm import MarkLLMAdapter

            options = dict(spec.options.get("watermark", {}))
            options.setdefault("seed", spec.seed)
            adapter = MarkLLMAdapter(**options)
            try:
                if adapter.worker_python:
                    rows = adapter.run(
                        [s.text for s in splits["test"]],
                        save_text=spec.evaluation.save_text,
                        attacker_spec=[asdict(c) for c in spec.attackers],
                        experiment=spec.to_dict(),
                    )
                else:
                    attackers = {c.name: load_attacker(runner, c) for c in spec.attackers}
                    rows = adapter.run(
                        [s.text for s in splits["test"]],
                        attackers or None,
                        spec.evaluation.save_text,
                    )
            finally:
                adapter.close()
            write_json(runner.store.root / runner.run_id / "watermark.json", rows)
            result = {
                "watermark": {"status": "pass", "rows": rows, "validation_status": "unverified"}
            }
        elif spec.options.get("feature_kind"):
            if spec.training.adversarial.enabled:
                raise ValueError("特征训练尚不支持对抗训练，不能忽略 enabled 配置")
            from opendetectrl.training.tasks import prepare_training_splits

            result = fit_feature_model(runner, prepare_training_splits(spec, splits))
        else:
            from opendetectrl.training.tasks import run_training_task

            result = run_training_task(runner, splits)
        from opendetectrl.core.resources import check_resources

        check_resources()
        failed = any(item.get("status") in ("fail", "needs_setup") for item in result.values())
        runner.store.update(task, "fail" if failed else "pass")
        return result
    except Exception as error:
        from .runner import CancelledError

        if isinstance(error, CancelledError):
            raise
        if (runner.store.get(task) or {}).get("state") == "cancelled":
            raise CancelledError("任务已取消，不能由后续异常改写终态") from error
        detail = classify_failure(error, spec.task)
        status = (
            "needs_setup"
            if detail["reason"]
            in ("missing_dependency", "missing_artifact", "authorization_required")
            else "fail"
        )
        runner.store.update(task, status, detail)
        return {spec.task: {"status": status, "detail": detail}}
