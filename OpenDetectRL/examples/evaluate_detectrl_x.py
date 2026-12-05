#!/usr/bin/env python
"""Example: multi-dimensional evaluation of all detectors on DetectRL-X.

This example demonstrates the full OpenDetectRL workflow:

1. Load DetectRL-X through the unified dataset API (``load_dataset``);
2. Iterate over every registered detector (``list_detectors`` / ``load_detector``);
3. Calibrate the decision threshold on the train split, then evaluate on the
   test split with standard metrics (AUROC / AUPRC / Acc / F1 / TPR@FPR);
4. Slice the test set by metadata dimensions (language / domain / generator /
   attack / length / operation) and report per-dimension AUROC;
5. Emit a per-detector pass/fail report with example predictions.

Usage::

    # 正式默认：英文，每组 50 条，train/test 各 2400 条，seed=0
    python examples/evaluate_detectrl_x.py
    # 显式小样本覆盖：沿用总量采样兼容模式
    python examples/evaluate_detectrl_x.py --max-train 100 --max-test 300
    python examples/evaluate_detectrl_x.py --detectors fast_detect_gpt roberta_openai
    # 英文子集 + domain × model × language × label 均等采样（每组 5 条）
    python examples/evaluate_detectrl_x.py --languages en --n-per-group 5
    # 全部英文 academic 数据，不采样，并保存逐样本分数
    python examples/evaluate_detectrl_x.py --domains academic --full-dataset --save-scores

Outputs (under ``examples/results`` by default):
    - ``detectrl_x_eval.json``  — full machine-readable results
    - ``detectrl_x_eval.md``    — human-readable report with examples
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.metrics import roc_auc_score

from opendetectrl import list_detectors, load_detector
from opendetectrl.core.config import (
    DEFAULT_BATCH_SIZE, DEFAULT_MAX_ATTEMPTS, DEFAULT_PROXY_MODEL,
    DEFAULT_SEED, resolve_model_path,
)
from opendetectrl.datasets import (
    filter_samples,
    get_unique_values,
    load_dataset,
    sample_balanced,
)
from opendetectrl.detectors.presets import SKIP_REASONS, default_detector_kwargs
from opendetectrl.evaluation import calibrate_threshold, compute_metrics
from examples.detectors._common import add_sampling_arguments, normalize_sampling_arguments

# 代理（源）模型：需要 LM 的检测器统一使用 Qwen3-4B（缓存在
# MODEL_CACHE_DIR；DetectRL-X 亦包含 Qwen-Max 生成文本，匹配度高）。
PROXY_MODEL_REPO = DEFAULT_PROXY_MODEL

# 仅切换论文实验所用模型；采样、扰动次数、精度与阈值协议仍沿用框架。
# DetectGPT: https://github.com/eric-mitchell/detect-gpt/blob/main/paper_scripts/main.sh
# DetectLLM: https://github.com/mbzuai-nlp/DetectLLM/blob/main/run.sh
# Fast-DetectGPT: https://github.com/baoguangsheng/fast-detect-gpt/blob/main/gpt3to4.sh
# Binoculars: https://github.com/ahans30/Binoculars/blob/main/binoculars/detector.py
OFFICIAL_MODEL_ARGS = {
    "proxy_model": "EleutherAI/gpt-neo-2.7B",
    "observer_model": "tiiuae/falcon-7b",
    "performer_model": "tiiuae/falcon-7b-instruct",
    "fast_sampling_model": "EleutherAI/gpt-j-6B",
    "fast_scoring_model": "EleutherAI/gpt-neo-2.7B",
}
OFFICIAL_MASK_MODEL = "google-t5/t5-3b"
OFFICIAL_DETECTORS = (
    "log_likelihood", "rank", "log_rank", "entropy", "detect_gpt",
    "fast_detect_gpt", "npr", "lrr", "binoculars",
)


# Dimensions to slice the test set by (auto-skipped when not present).
DIMENSIONS = [
    "language",
    "domain",
    "generator",
    "attack_type",
    "attack_strategy",
    "length_bucket",
    "operation",
]


# ---------------------------------------------------------------------------
# Detector configuration: shared presets (opendetectrl.detectors.presets)
# ---------------------------------------------------------------------------
#
# `default_detector_kwargs(name, proxy_model=...)` maps each detector to the
# checkpoint / proxy-model kwargs it expects; `SKIP_REASONS` lists detectors
# that need extra preparation (calibration scores, fitting, private
# checkpoints, ...) together with the reason. See examples/README or the
# presets module docstring for the full policy.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def subsample_balanced(samples, n, seed=DEFAULT_SEED):
    """Randomly keep at most ``n`` samples, balanced over the two labels."""
    rng = random.Random(seed)
    ai = [s for s in samples if s.label == 1]
    hu = [s for s in samples if s.label == 0]
    rng.shuffle(ai)
    rng.shuffle(hu)
    half = n // 2
    picked = ai[:half] + hu[:half]
    rng.shuffle(picked)
    return picked


def snippet(text: str, width: int = 90) -> str:
    text = " ".join(text.split())
    return text[:width] + ("..." if len(text) > width else "")


def format_metric(value):
    return f"{value:.3f}" if value is not None and np.isfinite(value) else "N/A"


def evaluate_dimensions(test_samples, test_labels, test_scores):
    """Per-dimension AUROC slices of an already-scored test set."""
    dims = {}
    for dim in DIMENSIONS:
        values = get_unique_values(test_samples, dim)
        if len(values) < 2:
            continue  # dimension not present in the loaded subset
        per_value = {}
        for v in values:
            idx = [i for i, s in enumerate(test_samples) if getattr(s, dim) == v]
            sl = test_labels[idx]
            ss = test_scores[idx]
            valid = np.isfinite(ss)
            sl, ss = sl[valid], ss[valid]
            if len(ss) < 10 or len(np.unique(sl)) < 2:
                continue
            per_value[str(v)] = float(roc_auc_score(sl, ss))
        if per_value:
            dims[dim] = {
                "auroc_per_value": per_value,
                "macro_auroc": float(np.mean(list(per_value.values()))),
                "n_values": len(per_value),
            }
    return dims


def detector_kwargs_from_args(name, args, proxy_model):
    """仅覆盖本轮模型配置；多模型方法保留独立的观察者/执行者。"""
    kwargs = default_detector_kwargs(name, proxy_model=proxy_model)
    if kwargs is None:
        return None
    if name == "binoculars":
        if args.observer_model:
            kwargs["observer_name_or_path"] = resolve_model_path(args.observer_model)
        if args.performer_model:
            kwargs["performer_name_or_path"] = resolve_model_path(args.performer_model)
    if args.model_preset == "official" and name in ("detect_gpt", "npr"):
        kwargs["mask_filling_model_name"] = resolve_model_path(OFFICIAL_MASK_MODEL)
    if name == "fast_detect_gpt":
        if args.fast_sampling_model:
            kwargs["sampling_model_name"] = resolve_model_path(args.fast_sampling_model)
        if args.fast_scoring_model:
            kwargs["scoring_model_name"] = resolve_model_path(args.fast_scoring_model)
    kwargs.update(batch_size=args.batch_size, seed=args.seed,
                  max_attempts=args.max_attempts)
    return kwargs


def load_evaluation_samples(args):
    """先按语言和领域过滤；全量模式不重采样、不合并原始划分。"""
    ds = load_dataset("detectrl_x")
    train_all = filter_samples(ds.load(split="train"), languages=args.languages,
                               domains=args.domains)
    test_all = filter_samples(ds.load(split="test"), languages=args.languages,
                              domains=args.domains)
    if not train_all or not test_all:
        raise ValueError("过滤后的 train/test 不能为空")
    if args.full_dataset:
        train_samples, test_samples = train_all, test_all
    elif args.n_per_group is not None:
        train_samples = sample_balanced(train_all, n_per_group=args.n_per_group, seed=args.seed)
        test_samples = sample_balanced(test_all, n_per_group=args.n_per_group, seed=args.seed)
    else:
        train_samples = subsample_balanced(train_all, args.max_train, args.seed)
        test_samples = subsample_balanced(test_all, args.max_test, args.seed)
    return train_all, test_all, train_samples, test_samples


def sample_manifest(samples):
    """记录输入顺序与完整内容的摘要，便于核对跨模型实验是否同一批数据。"""
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(json.dumps(sample.to_dict(), sort_keys=True,
                                 ensure_ascii=False).encode("utf-8") + b"\n")
    groups = Counter((s.domain, s.generator, s.language, s.label) for s in samples)
    return {
        "n_input": len(samples), "sha256": digest.hexdigest(),
        "label_counts": dict(Counter(str(s.label) for s in samples)),
        "groups": [dict(domain=d, generator=g, language=l, label=y, count=n)
                   for (d, g, l, y), n in sorted(groups.items())],
    }


def model_runtime_info(detector):
    """仅观测已加载对象；不改变加载精度、算法或 tokenizer。"""
    models = {}
    roles = {role: getattr(detector, role, None) for role in (
        "model", "scoring_model", "sampling_model", "observer_model", "performer_model")}
    perturber = getattr(detector, "perturber", None)
    if perturber is not None:
        roles["mask_model"] = getattr(perturber, "mask_model", None)
    for role, wrapper in roles.items():
        if wrapper is None:
            continue
        model = getattr(wrapper, "model", wrapper)
        config = getattr(model, "config", None)
        parameters = list(model.parameters()) if hasattr(model, "parameters") else []
        models[role] = {
            "name_or_path": getattr(wrapper, "model_name_or_path",
                                    getattr(config, "_name_or_path", None)),
            "model_type": getattr(config, "model_type", None),
            "weight_dtypes": sorted({str(p.dtype) for p in parameters}),
            "devices": sorted({str(p.device) for p in parameters}),
            "max_length": getattr(wrapper, "max_length", None),
        }
    settings = {key: getattr(detector, key) for key in (
        "n_perturbations", "n_perturbation_rounds", "criterion", "criterion_name",
        "max_token_observed") if hasattr(detector, key) and not callable(getattr(detector, key))}
    perturb_config = getattr(detector, "perturb_config", None)
    if perturb_config is not None:
        settings["perturbation"] = vars(perturb_config)
    return {"models": models, "settings": settings}


def save_sample_scores(output_dir, split, samples, scores):
    """保留每个输入；非法分数写 null 与类型，不猜测 NaN 的具体上游原因。"""
    if scores.shape != (len(samples),):
        raise ValueError("分数数量必须与输入样本数量一致")
    path = os.path.join(output_dir, f"{split}_scores.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for index, (sample, score) in enumerate(zip(samples, scores)):
            valid = bool(np.isfinite(score))
            reason = None if valid else ("nan_score" if np.isnan(score) else
                                         "positive_inf_score" if score > 0 else "negative_inf_score")
            row = sample.to_dict()
            row.update(index=index, split=split,
                       text_sha256=hashlib.sha256(sample.text.encode("utf-8")).hexdigest(),
                       score=float(score) if valid else None, valid=valid, invalid_reason=reason)
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def run_detector(name, kwargs, train_samples, test_samples, score_output_dir=None):
    """Score train + test once and compute overall & per-dimension metrics."""
    detector = load_detector(name, **kwargs)
    model_runtime = model_runtime_info(detector)
    print(f"  Actual model runtime: {model_runtime}")
    if score_output_dir is not None:
        os.makedirs(score_output_dir, exist_ok=True)
        with open(os.path.join(score_output_dir, "model_runtime.json"), "w", encoding="utf-8") as f:
            json.dump(model_runtime, f, ensure_ascii=False, indent=2)

    train_texts = [s.text for s in train_samples]
    train_labels = np.array([s.label for s in train_samples], dtype=int)
    test_texts = [s.text for s in test_samples]
    test_labels = np.array([s.label for s in test_samples], dtype=int)

    t0 = time.time()
    print(f"  Scoring train: {len(train_texts)} samples", flush=True)
    train_scores = np.asarray(detector.score(train_texts), dtype=float)
    if train_scores.shape != train_labels.shape:
        raise ValueError("train 分数数量必须与标签一致")
    score_files = {}
    if score_output_dir is not None:
        score_files["train"] = save_sample_scores(score_output_dir, "train", train_samples, train_scores)
    threshold = calibrate_threshold(train_scores, train_labels, method="youden")
    print(f"  Scoring test: {len(test_texts)} samples", flush=True)
    test_scores = np.asarray(detector.score(test_texts), dtype=float)
    if test_scores.shape != test_labels.shape:
        raise ValueError("test 分数数量必须与标签一致")
    if score_output_dir is not None:
        score_files["test"] = save_sample_scores(score_output_dir, "test", test_samples, test_scores)
    elapsed = time.time() - t0

    detector.threshold = threshold
    fpr_threshold = calibrate_threshold(train_scores, train_labels, method="fpr_0.01")
    overall = compute_metrics(test_labels, test_scores, threshold=threshold,
                              fpr_threshold=fpr_threshold)
    dims = evaluate_dimensions(test_samples, test_labels, test_scores)

    # Example predictions: one human-written and one AI-generated text.
    examples = []
    for wanted_label in (0, 1):
        for i, s in enumerate(test_samples):
            if s.label == wanted_label and np.isfinite(test_scores[i]):
                pred = "ai" if test_scores[i] > threshold else "human"
                examples.append({
                    "label": "human" if wanted_label == 0 else "ai",
                    "text": snippet(s.text),
                    "score": float(test_scores[i]),
                    "predicted": pred,
                    "correct": pred == ("human" if wanted_label == 0 else "ai"),
                })
                break

    return {
        "threshold": float(threshold),
        "n_train_filtered": int((~np.isfinite(train_scores)).sum()),
        "constant_scores": len(np.unique(test_scores[np.isfinite(test_scores)])) == 1,
        "runtime": {"batch_size": detector.batch_size, "seed": detector.seed,
                    "max_attempts": detector.max_attempts},
        "overall": overall,
        "dimensions": dims,
        "examples": examples,
        "elapsed_sec": round(elapsed, 1),
        "model_runtime": model_runtime,
        "score_files": score_files,
    }


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def render_markdown(results, dataset_info, args):
    lines = [
        "# OpenDetectRL × DetectRL-X — Detector Evaluation Report",
        "",
        f"- Dataset: DetectRL-X ({dataset_info})",
        f"- Sampling: FULL DATASET (不采样), languages={args.languages}"
        if getattr(args, "full_dataset", False) else
        f"- Sampling: languages={args.languages}, n_per_group={args.n_per_group}"
        if args.n_per_group is not None else
        f"- CLI: `--max-train {args.max_train} --max-test {args.max_test}`",
        f"- Domains: {getattr(args, 'domains', None)}",
        "- Calibration: train split, Youden's J threshold",
        f"- Model preset: {getattr(args, 'model_preset', 'default')} (仅模型配置)",
        f"- Proxy model: {getattr(args, 'proxy_model', PROXY_MODEL_REPO)}",
        f"- Binoculars observer override: {getattr(args, 'observer_model', None)}",
        f"- Binoculars performer override: {getattr(args, 'performer_model', None)}",
        f"- Fast-DetectGPT sampling override: {getattr(args, 'fast_sampling_model', None)}",
        f"- Fast-DetectGPT scoring override: {getattr(args, 'fast_scoring_model', None)}",
        "",
    ]

    # Which dimensions actually appeared in the test subset?
    active_dims = []
    for r in results.values():
        if r.get("status") == "pass":
            for d in r["dimensions"]:
                if d not in active_dims:
                    active_dims.append(d)

    header = ["Detector", "Status", "Time(s)", "AUROC", "AUPRC", "Acc", "F1"]
    header += [f"AUROC-{d}" for d in active_dims]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for name, r in results.items():
        if r["status"] != "pass":
            lines.append(f"| {name} | {r['status'].upper()} | - | - | - | - | - |"
                         + " - |" * len(active_dims))
            continue
        ov = r["overall"]
        row = [
            name, "PASS", str(r["elapsed_sec"]),
            format_metric(ov.get("roc_auc")), format_metric(ov.get("avg_precision")),
            f"{ov['accuracy']:.3f}", f"{ov['f1']:.3f}",
        ]
        for d in active_dims:
            dim = r["dimensions"].get(d)
            row.append(f"{dim['macro_auroc']:.3f}" if dim else "-")
        lines.append("| " + " | ".join(row) + " |")

    # Per-detector detail + examples.
    lines += ["", "## Per-Detector Details", ""]
    for name, r in results.items():
        if r["status"] == "pass":
            lines.append(f"### {name} — PASS ({r['elapsed_sec']}s)")
            lines.append("")
            for ex in r["examples"]:
                mark = "OK" if ex["correct"] else "MISS"
                lines.append(
                    f"- [{mark}] **{ex['label']}** text: \"{ex['text']}\" "
                    f"→ score={ex['score']:.4f} → pred=**{ex['predicted']}**"
                )
            for dim, info in r["dimensions"].items():
                vals = ", ".join(
                    f"{v}={a:.3f}" for v, a in sorted(info["auroc_per_value"].items())
                )
                lines.append(f"- AUROC by **{dim}** (macro={info['macro_auroc']:.3f}): {vals}")
            lines.append("")
        elif r["status"] == "fail":
            lines.append(f"### {name} — FAIL")
            lines.append("")
            lines.append(f"```{r['error']}```")
            lines.append("")
        else:
            lines.append(f"### {name} — SKIP ({r.get('reason', 'needs special setup')})")
            lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_sampling_arguments(parser)
    parser.add_argument("--domains", nargs="+", default=None,
                        choices=("academic", "news", "novel", "seo", "webtext", "wiki"),
                        help="仅评估指定领域；默认保留全部领域")
    parser.add_argument("--full-dataset", action="store_true",
                        help="使用过滤后的全部 train/test，不能与采样数量参数混用")
    parser.add_argument("--save-scores", action="store_true",
                        help="保存每条 train/test 分数及实际模型精度，便于诊断")
    parser.add_argument("--detectors", nargs="*", default=None,
                        help="Only run these detectors (default: all registered)")
    parser.add_argument("--output-dir", default=os.path.join(
        os.path.dirname(__file__), "results"))
    parser.add_argument("--model-preset", choices=("default", "official"), default="default",
                        help="official 使用九方法论文实验模型，不改变算法与评估协议")
    parser.add_argument("--proxy-model", default=None,
                        help="本轮主代理模型仓库或本地路径，不修改项目默认值")
    parser.add_argument("--observer-model", default=None,
                        help="仅覆盖 Binoculars 观察者，使用配对的 Base 模型")
    parser.add_argument("--performer-model", default=None,
                        help="仅覆盖 Binoculars 执行者，使用配对的 Instruct 模型")
    parser.add_argument("--fast-sampling-model", default=None,
                        help="仅覆盖 Fast-DetectGPT 的采样/reference 模型")
    parser.add_argument("--fast-scoring-model", default=None,
                        help="仅覆盖 Fast-DetectGPT 的打分模型")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    args = parser.parse_args(argv)
    if args.model_preset == "official":
        if any(getattr(args, key) is not None for key in OFFICIAL_MODEL_ARGS):
            parser.error("official 模型预设不能与独立模型覆盖参数混用")
        for key, model in OFFICIAL_MODEL_ARGS.items():
            setattr(args, key, model)
        if not args.detectors:
            args.detectors = list(OFFICIAL_DETECTORS)
        elif any(name not in OFFICIAL_DETECTORS for name in args.detectors):
            parser.error("official 模型预设目前仅支持九个统计检测方法")
    elif args.proxy_model is None:
        args.proxy_model = PROXY_MODEL_REPO
    if args.full_dataset:
        if any(getattr(args, key) is not None for key in ("n_per_group", "max_train", "max_test")):
            parser.error("--full-dataset 不能与 --n-per-group/--max-train/--max-test 混用")
        return args
    return normalize_sampling_arguments(parser, args)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 解析本轮代理模型路径；模型切换不改变数据采样或算法公式。
    proxy_model = resolve_model_path(args.proxy_model)
    print(f"Proxy model: {args.proxy_model} -> {proxy_model}")

    # --- Load DetectRL-X -------------------------------------------------
    print("=" * 72)
    print("Loading DetectRL-X ...")
    train_all, test_all, train_samples, test_samples = load_evaluation_samples(args)
    print(f"  filtered to languages={args.languages}, domains={args.domains}: "
          f"train={len(train_all)}, test={len(test_all)}")
    manifest = {"train": sample_manifest(train_samples), "test": sample_manifest(test_samples)}
    with open(os.path.join(args.output_dir, "dataset_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"  Input manifest: {manifest}")
    dataset_info = (
        f"train={len(train_samples)} (of {len(train_all)}), "
        f"test={len(test_samples)} (of {len(test_all)})"
    )
    print(f"  {dataset_info}")
    for dim in DIMENSIONS:
        vals = get_unique_values(test_samples, dim)
        if len(vals) >= 2:
            print(f"  test dim [{dim}]: {len(vals)} values -> {vals}")
    print()

    # --- Run detectors -----------------------------------------------------
    names = args.detectors or list_detectors()
    results = {}
    for name in names:
        print("-" * 72)
        print(f"[{name}]")
        kwargs = detector_kwargs_from_args(name, args, proxy_model)
        if kwargs is None:
            reason = SKIP_REASONS.get(name, "needs special setup")
            print(f"  SKIP: {reason}")
            results[name] = {"status": "skip", "reason": reason}
            continue
        print(f"  Detector config: {kwargs}")
        try:
            if args.save_scores:
                res = run_detector(name, kwargs, train_samples, test_samples,
                                   score_output_dir=args.output_dir)
            else:
                res = run_detector(name, kwargs, train_samples, test_samples)
            res["status"] = "pass"
            results[name] = res
            ov = res["overall"]
            print(f"  PASS ({res['elapsed_sec']}s)  AUROC={format_metric(ov.get('roc_auc'))}  "
                  f"Acc={ov['accuracy']:.3f}  F1={ov['f1']:.3f}  "
                  f"thr={res['threshold']:.4f}")
            for dim, info in res["dimensions"].items():
                print(f"    AUROC-{dim} (macro): {info['macro_auroc']:.3f} "
                      f"over {info['n_values']} values")
            for ex in res["examples"]:
                print(f"    example [{ex['label']}]: score={ex['score']:.4f} "
                      f"-> {ex['predicted']} ({'OK' if ex['correct'] else 'MISS'})")
        except Exception as e:
            traceback.print_exc()
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
            print(f"  FAIL  {err}")
            results[name] = {"status": "fail", "error": err}
        results[name]["config"] = kwargs

    # --- Summary -----------------------------------------------------------
    n_pass = sum(1 for r in results.values() if r["status"] == "pass")
    n_fail = sum(1 for r in results.values() if r["status"] == "fail")
    n_skip = sum(1 for r in results.values() if r["status"] == "skip")
    print("=" * 72)
    print(f"SUMMARY: PASS={n_pass}  FAIL={n_fail}  SKIP={n_skip}")
    for name, r in results.items():
        if r["status"] == "fail":
            print(f"  x {name}: {r['error']}")

    # --- Save reports --------------------------------------------------------
    json_path = os.path.join(args.output_dir, "detectrl_x_eval.json")
    md_path = os.path.join(args.output_dir, "detectrl_x_eval.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "dataset": dataset_info,
                   "dataset_manifest": manifest, "results": results}, f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(results, dataset_info, args))
    print(f"\nSaved: {json_path}\nSaved: {md_path}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
