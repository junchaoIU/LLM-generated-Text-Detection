"""每个检测器独立 example 脚本的公共逻辑。

本目录下每个 ``<detector_name>.py`` 都是一个自包含的检测器使用示例，
完整覆盖检测器生命周期：

1. **加载数据** — 从 DetectRL-X 英文子集中按 domain × model × language
   × label 均等采样，每组 50 条，train / test 各 2400 条；
2. **构造检测器** — 显式传入参数（模型名、扰动次数、阈值等），方便参考；
3. **单条演示** — 取几条文本调用 ``detector.predict()``，展示
   ``DetectionResult``（score / label / confidence / metadata）；
4. **批量评估** — train 集上校准 Youden's J 阈值，test 集上计算
   AUROC / AUPRC / Acc / F1，打印结果。

单独运行某个示例::

    python examples/detectors/detect_gpt.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np  # noqa: E402
from opendetectrl.core.config import (  # noqa: E402
    DEFAULT_BATCH_SIZE, DEFAULT_EVAL_LANGUAGES, DEFAULT_EVAL_N_PER_GROUP,
    DEFAULT_SEED,
)

from opendetectrl.datasets import (  # noqa: E402
    filter_samples,
    load_dataset,
    sample_balanced,
)
from opendetectrl.evaluation import (  # noqa: E402
    calibrate_threshold,
    compute_metrics,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "detectors")

# 统一打分 batch：大词表模型整批 softmax 可能 OOM，逐条分批打分。
SCORE_BATCH_SIZE = DEFAULT_BATCH_SIZE


# ═══════════════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════════════

def add_sampling_arguments(parser):
    """正式评估共用采样参数；显式覆盖用于 smoke 或其他语言实验。"""
    parser.add_argument("--languages", nargs="*", default=list(DEFAULT_EVAL_LANGUAGES),
                        help="默认仅英文；可指定其他语言，空列表表示全部语言")
    parser.add_argument("--n-per-group", type=int, default=None,
                        help=f"每个 domain × generator × language × label 组采样数，"
                             f"默认 {DEFAULT_EVAL_N_PER_GROUP}，优先于 --max-* 参数")
    parser.add_argument("--max-train", type=int, default=None,
                        help="显式启用旧版总量采样；未指定 --n-per-group 时生效")
    parser.add_argument("--max-test", type=int, default=None,
                        help="显式启用旧版总量采样；未指定 --n-per-group 时生效")


def normalize_sampling_arguments(parser, args):
    """无覆盖时用统一分组采样，显式 --max-* 保留原有 100/300 回退。"""
    if args.n_per_group is None and args.max_train is None and args.max_test is None:
        args.n_per_group = DEFAULT_EVAL_N_PER_GROUP
    if args.n_per_group is not None and args.n_per_group <= 0:
        parser.error("--n-per-group 必须大于 0")
    args.max_train = 100 if args.max_train is None else args.max_train
    args.max_test = 300 if args.max_test is None else args.max_test
    if args.max_train < 2 or args.max_test < 2:
        parser.error("--max-train 和 --max-test 必须至少为 2")
    return args


def load_detectrl_x_en(n_per_group: int = DEFAULT_EVAL_N_PER_GROUP,
                      seed: int = DEFAULT_SEED):
    """加载 DetectRL-X 英文子集，按 domain × model × language × label 均等采样。

    DetectRL-X 英文子集包含 4 个生成模型（deepseek-v3, gemini-2.5-flash,
    gpt-4o, qwen-max）× 6 个领域（academic, news, novel, seo, webtext,
    wiki）= 24 个 cell。每个 cell 内按 human/AI 标签均分，共 48 组，
    ``n_per_group`` 控制每组采样数，默认 50 得到约 2400 条样本。

    Args:
        n_per_group: 每组采样数（48 组 × n_per_group = 总样本数）。
        seed: 随机种子。

    Returns:
        ``(train_samples, test_samples)`` — 两个 :class:`DatasetSample` 列表。
    """
    ds = load_dataset("detectrl_x")
    train_all = filter_samples(ds.load(split="train"), languages=DEFAULT_EVAL_LANGUAGES)
    test_all = filter_samples(ds.load(split="test"), languages=DEFAULT_EVAL_LANGUAGES)

    train = sample_balanced(train_all, n_per_group=n_per_group, seed=seed)
    test = sample_balanced(test_all, n_per_group=n_per_group, seed=seed)

    print(f"DetectRL-X (en): train={len(train)} (of {len(train_all)}), "
          f"test={len(test)} (of {len(test_all)}) "
          f"[domain × model × language × label, n_per_group={n_per_group}]")
    return train, test


# ═══════════════════════════════════════════════════════════════════════════
# 评估与报告
# ═══════════════════════════════════════════════════════════════════════════

def _score_in_batches(detector, texts):
    """BaseDetector 统一分批；完整调用只设置一次随机种子。"""
    return np.asarray(detector.score(texts), dtype=float)


def _snippet(text: str, width: int = 90) -> str:
    text = " ".join(text.split())
    return text[:width] + ("..." if len(text) > width else "")


def _save_result(result: dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{result['detector']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return path


def evaluate_and_report(
    name: str,
    detector,
    train_samples,
    test_samples,
    note: str = None,
    methods: list = None,
    verbose: bool = True,
) -> dict:
    """在 train 上校准阈值，在 test 上评估，返回完整结果 dict 并保存 JSON。

    Args:
        name: 检测器名称。
        detector: 已构造好的检测器实例。
        train_samples: 训练集样本列表。
        test_samples: 测试集样本列表。
        note: 可选备注（写入结果 JSON）。
        methods: 阈值校准方法列表，可选 ``"youden"`` / ``"f1"`` / ``"eer"``
            / ``"fpr_0.1"``（固定 FPR=10%）等。默认 ``["youden"]``。
        verbose: 是否打印结果摘要，默认 True。

    Returns:
        完整结果 dict，包含 ``thresholds``（各方法阈值）、
        ``metrics``（各方法指标）、``examples``（示例预测）、
        ``elapsed_sec``（耗时）等。
    """
    if methods is None:
        methods = ["youden"]

    train_texts = [s.text for s in train_samples]
    train_labels = np.array([s.label for s in train_samples], dtype=int)
    test_texts = [s.text for s in test_samples]
    test_labels = np.array([s.label for s in test_samples], dtype=int)

    t0 = time.time()
    train_scores = _score_in_batches(detector, train_texts)
    test_scores = _score_in_batches(detector, test_texts)
    elapsed = time.time() - t0

    # ── 对每种方法分别校准阈值并计算指标 ──
    all_metrics = {}
    thresholds = {}
    for method in methods:
        th = calibrate_threshold(train_scores, train_labels, method=method)
        target_fpr = float(method.split("_", 1)[1]) if method.startswith("fpr_") else 0.01
        fpr_th = calibrate_threshold(train_scores, train_labels, method=f"fpr_{target_fpr}")
        m = compute_metrics(test_labels, test_scores, threshold=th,
                            target_fpr=target_fpr, fpr_threshold=fpr_th)
        all_metrics[method] = m
        thresholds[method] = float(th)

    # 主方法（第一个）的指标和阈值
    primary_method = methods[0]
    primary_threshold = thresholds[primary_method]
    detector.threshold = primary_threshold

    # ── 示例预测（用主方法阈值）──
    examples = []
    for wanted_label, wanted_name in [(0, "human"), (1, "ai")]:
        for i, s in enumerate(test_samples):
            if s.label == wanted_label and np.isfinite(test_scores[i]):
                pred = "ai" if test_scores[i] > primary_threshold else "human"
                examples.append({
                    "label": wanted_name,
                    "text": _snippet(s.text),
                    "score": float(test_scores[i]),
                    "predicted": pred,
                    "correct": pred == wanted_name,
                })
                break

    # ── 构建完整结果 ──
    result = {
        "detector": name,
        "status": "pass",
        "dataset": "detectrl_x / en",
        "n_train": len(train_samples),
        "n_test": len(test_samples),
        "n_train_filtered": int((~np.isfinite(train_scores)).sum()),
        "n_test_filtered": int((~np.isfinite(test_scores)).sum()),
        "constant_scores": len(np.unique(test_scores[np.isfinite(test_scores)])) == 1,
        "runtime": {"batch_size": detector.batch_size, "seed": detector.seed,
                    "max_attempts": detector.max_attempts},
        "thresholds": thresholds,
        "metrics": all_metrics,
        "examples": examples,
        "elapsed_sec": round(elapsed, 1),
    }
    if note:
        result["note"] = note

    # ── 打印摘要 ──
    if verbose:
        for method in methods:
            th = thresholds[method]
            m = all_metrics[method]
            if method.startswith("fpr_"):
                label = f"FPR={float(method.split('_', 1)[1]):.0%}"
            else:
                label = {"youden": "Youden's J", "f1": "F1-max", "eer": "EER"}[method]
            auc = f"{m['roc_auc']:.3f}" if np.isfinite(m["roc_auc"]) else "N/A"
            ap = f"{m['avg_precision']:.3f}" if np.isfinite(m["avg_precision"]) else "N/A"
            print(f"  [{label}] 阈值={th:.4f}  "
                  f"AUROC={auc}  AUPRC={ap}  "
                  f"Acc={m['accuracy']:.3f}  F1={m['f1']:.3f}")
        print(f"  耗时: {elapsed:.1f}s")

        print(f"\n  示例预测 (阈值={primary_threshold:.4f}, {primary_method}):")
        for ex in examples:
            mark = "✓" if ex["correct"] else "✗"
            print(f"    [{mark}] true={ex['label']}  pred={ex['predicted']}  "
                  f"score={ex['score']:.4f}  "
                  f"\"{_snippet(ex['text'], 70)}\"")

    # ── 保存 JSON ──
    path = _save_result(result)
    if verbose:
        print(f"\n  结果已保存: {path}")

    return result


def save_skip_result(name: str, reason: str) -> str:
    """记录需要额外配置才能运行的检测器（SKIP），保存 JSON 并返回路径。"""
    path = _save_result({
        "detector": name,
        "status": "skip",
        "dataset": "detectrl_x / en",
        "reason": reason,
    })
    print(f"[{name}] SKIP  {reason}")
    print(f"Saved: {path}")
    return path