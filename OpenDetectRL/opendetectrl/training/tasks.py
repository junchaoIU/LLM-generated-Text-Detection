"""少样本、来源归因与增量实验模板，复用隔离的训练数据。"""

from dataclasses import replace
import random
import time

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from opendetectrl.datasets.provenance import audit_splits, training_splits
from .trainer import HFDetectorTrainer


def prepare_training_splits(spec, splits):
    if set(splits) == {"train", "test"}:
        splits = training_splits(splits["train"], splits["test"], spec.seed, spec.data.group_key)
    elif set(splits) != {"train", "validation", "calibration", "test"}:
        raise ValueError("请提供 train/test 或完整四个 split；不能丢弃部分显式划分")
    if any(not rows for rows in splits.values()):
        raise ValueError("训练、验证、校准、测试划分不能为空")
    if any(
        row["text_overlap"] or row["source_overlap"]
        for row in audit_splits(splits, spec.data.group_key)["overlaps"]
    ):
        raise ValueError("训练划分存在文本或来源泄漏")
    labels = {s.label for s in splits["train"]}
    if len(labels) < 2 or any(
        {s.label for s in splits[name]} != labels for name in ("validation", "calibration")
    ):
        raise ValueError("训练、验证、校准必须覆盖相同类别")
    return splits


def fewshot_samples(samples, shots, seed=0):
    if type(shots) is not int or shots < 1:
        raise ValueError("shots 必须为正整数")
    rng = random.Random(seed)
    result = []
    for label in sorted({s.label for s in samples}):
        rows = [s for s in samples if s.label == label]
        if len(rows) < shots:
            raise ValueError("少样本预算超过某类别的样本数")
        result.extend(rng.sample(rows, shots))
    return result


def attribution_samples(samples, label2id):
    result = []
    for sample in samples:
        origin = "human" if sample.label == 0 else sample.generator
        if origin not in label2id:
            raise ValueError("来源归因 label2id 未包含: " + origin)
        result.append(replace(sample, label=label2id[origin]))
    return result


def multiclass_metrics(labels, probabilities):
    import numpy as np

    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if (
        probabilities.ndim != 2
        or len(probabilities) != len(labels)
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("来源归因概率矩阵无效")
    predictions = probabilities.argmax(-1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=list(range(probabilities.shape[1]))
        ).tolist(),
    }


def evaluate_checkpoint(spec, splits, trained):
    from .trainer import TrainedClassifier

    detector = TrainedClassifier(
        trained["model_path"],
        spec.training.ai_class_index,
        spec.batch_size,
        spec.seed,
        device=spec.training.model.device,
        max_length=spec.training.max_length,
    )
    if spec.task == "attribution":
        try:
            return {
                "test_metrics": multiclass_metrics(
                    [s.label for s in splits["test"]],
                    detector.predict_proba([s.text for s in splits["test"]]),
                )
            }
        finally:
            from opendetectrl.core.model_manager import ModelManager

            ModelManager.unload(detector)
    from opendetectrl.core.specs import ComponentSpec
    from opendetectrl.experiments.runner import ExperimentRunner

    component = ComponentSpec(
        "trained_classifier",
        {
            "model_path": trained["model_path"],
            "ai_class_index": spec.training.ai_class_index,
            "max_length": spec.training.max_length,
            "device": spec.training.model.device,
        },
    )
    evaluation_spec = replace(spec, task="evaluate", detectors=[component])
    try:
        evaluation = ExperimentRunner(evaluation_spec, detector_factory=lambda _: detector).run(
            splits
        )
    finally:
        from opendetectrl.core.model_manager import ModelManager

        ModelManager.unload(detector)
    entry = evaluation["results"]["trained_classifier"]
    if entry["status"] != "pass":
        raise ValueError("训练完成但独立校准／测试失败: " + str(entry.get("detail")))
    if any(item.get("status") != "pass" for item in entry.get("attacks", {}).values()):
        raise ValueError("检查点已保存，但独立攻击评估未全部通过")
    return {"evaluation": evaluation["results"]}


def adversarial_training(runner, splits):
    """每轮只攻击原始 train；目标反馈来自上一轮检查点，阈值只用 train。"""
    from opendetectrl.core.specs import ComponentSpec
    from opendetectrl.datasets.provenance import manifest
    from opendetectrl.evaluation.evaluator import calibrate_threshold
    from opendetectrl.experiments.artifacts import fingerprint, write_json
    from opendetectrl.experiments.tasks import attack_samples
    from .trainer import TrainedClassifier

    spec, previous = runner.spec, runner.spec.training
    if not spec.attackers:
        raise ValueError("对抗训练必须选择攻击器")
    dependent = any(c.target_dependent or c.name == "textattack" for c in spec.attackers)
    trained, history = None, []
    root = runner.store.root / runner.run_id
    if dependent:
        trained = HFDetectorTrainer(previous, root / "warmup", spec.seed).train(splits)
    for index in range(previous.adversarial.rounds):
        runner._check_cancel(runner.run_id, time.monotonic())
        target, detector, threshold = None, None, 0.5
        if dependent:
            target = ComponentSpec(
                "trained_classifier",
                {
                    "model_path": trained["model_path"],
                    "ai_class_index": previous.ai_class_index,
                    "device": previous.model.device,
                    "max_length": previous.max_length,
                },
            )
            detector = TrainedClassifier(
                **target.kwargs, batch_size=spec.batch_size, seed=spec.seed
            )
            scores = detector.score([s.text for s in splits["train"]])
            threshold = calibrate_threshold(
                scores, [s.label for s in splits["train"]], method=spec.evaluation.threshold_method
            )
        augmented = (
            list(splits["train"])
            if previous.adversarial.include_clean
            else [s for s in splits["train"] if s.label == 0]
        )
        attacks = {}
        try:
            for component in spec.attackers:
                needs_target = component.target_dependent or component.name == "textattack"
                variants, quality, key = attack_samples(
                    runner,
                    component,
                    splits["train"],
                    detector,
                    threshold,
                    fingerprint(target.kwargs) if needs_target else None,
                    target if needs_target else None,
                )
                seen_rows = {(s.text, s.label) for s in augmented}
                for sample in variants:
                    if sample.label == 1 and (sample.text, sample.label) not in seen_rows:
                        augmented.append(sample)
                        seen_rows.add((sample.text, sample.label))
                attacks[component.name] = {"attack_key": key, "quality": quality}
        finally:
            if detector is not None:
                from opendetectrl.core.model_manager import ModelManager

                ModelManager.unload(detector)
        training_splits = dict(splits, train=augmented)
        prepare_training_splits(spec, training_splits)
        if trained is not None:
            previous = replace(
                previous,
                model=replace(
                    previous.model, name=trained["model_path"], revision=None, local_files_only=True
                ),
                resume_checkpoint=None,
            )
        trained = HFDetectorTrainer(previous, root / f"adversarial_{index}", spec.seed).train(
            training_splits
        )
        history.append(
            {
                "round": index,
                "train": manifest(training_splits["train"]),
                "attacks": attacks,
                "target_checkpoint": target.kwargs["model_path"] if target else None,
                "threshold_fit_split": "train" if dependent else None,
                "model_path": trained["model_path"],
            }
        )
    protocol = {
        "rounds": history,
        "clean_train": manifest(splits["train"]),
        "protected_splits": {k: manifest(splits[k]) for k in ("validation", "calibration", "test")},
        "test_used_for_training": False,
    }
    write_json(root / "adversarial_training.json", protocol)
    trained["adversarial_training"] = protocol
    return trained


def run_training_task(runner, splits):
    spec = runner.spec
    splits = prepare_training_splits(spec, splits)
    if spec.training.adversarial.enabled and (
        spec.task not in ("train", "fewshot")
        or spec.options.get("feature_kind")
        or set(spec.training.label2id) != {"human", "ai"}
    ):
        raise ValueError("对抗训练目前仅支持二分类 train/fewshot，不支持归因、增量或特征训练")
    if spec.task == "attribution":
        splits = {
            name: attribution_samples(rows, spec.training.label2id) for name, rows in splits.items()
        }
    if spec.task == "fewshot":
        splits = dict(
            splits, train=fewshot_samples(splits["train"], spec.options.get("shots", 10), spec.seed)
        )
    if spec.task == "incremental":
        stages = spec.options.get("stages")
        if (
            not isinstance(stages, list)
            or not stages
            or any(not isinstance(stage, list) or not stage for stage in stages)
        ):
            raise ValueError("增量任务须提供非空 stages: [[generator...], ...]")
        all_names = [name for stage in stages for name in stage]
        available = {s.generator for s in splits["train"] if s.label == 1}
        if any(not isinstance(name, str) or name not in available for name in all_names) or len(
            all_names
        ) != len(set(all_names)):
            raise ValueError("增量阶段生成器必须存在于训练集且不能重复")
        results, seen, previous = {}, set(), spec.training
        for index, stage in enumerate(stages):
            if seen & set(stage):
                raise ValueError("增量阶段中重复引入生成器")
            seen.update(stage)
            filtered = {
                name: [s for s in rows if s.label == 0 or s.generator in seen]
                for name, rows in splits.items()
            }
            trained = HFDetectorTrainer(
                previous, runner.store.root / runner.run_id / f"stage_{index}", spec.seed
            ).train(filtered)
            metrics = evaluate_checkpoint(replace(spec, training=previous), filtered, trained)
            previous = replace(
                previous,
                model=replace(
                    previous.model, name=trained["model_path"], revision=None, local_files_only=True
                ),
                resume_checkpoint=None,
            )
            results[str(index)] = dict(trained, seen_generators=sorted(seen), **metrics)
        return {
            "incremental": {"status": "pass", "stages": results, "validation_status": "unverified"}
        }
    trained = (
        adversarial_training(runner, splits)
        if spec.training.adversarial.enabled
        else HFDetectorTrainer(
            spec.training, runner.store.root / runner.run_id / "training", spec.seed
        ).train(splits)
    )
    trained.update(evaluate_checkpoint(spec, splits, trained))
    return {"training": trained}
