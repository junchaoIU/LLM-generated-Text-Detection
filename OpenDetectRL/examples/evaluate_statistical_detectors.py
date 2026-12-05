#!/usr/bin/env python
"""批量评估"只需一个代理模型提取特征"的统计类检测器。

这是检测器完善计划的第一类（最好处理的一类）：零样本统计检测器，
构造时只需传入一个代理（源）模型 ``model_name``，无需训练、校准数据
或私有 checkpoint。一次运行覆盖全部 13 个：

    baselines  : log_likelihood / rank / log_rank / entropy
    似然比值   : lrr
    生成扰动   : dna_gpt
    语法纠错   : gecscore
    token 统计 : gpt_who / gltr / polish_ratio
    表征类     : text_fluoroscopy / seqxgpt / biscope

流程与 ``examples/detectors/<name>.py`` 单体脚本一致：DetectRL-X 英文子集
按 domain × model × language × label 均等采样，train 校准阈值
（Youden's J / F1-max / FPR=10%），test 计算指标；每个检测器单独
保存 ``results/detectors/<name>.json``，单个失败不影响其余。

用法::

    python examples/evaluate_statistical_detectors.py
    python examples/evaluate_statistical_detectors.py --proxy-model Qwen/Qwen3-1.7B
    python examples/evaluate_statistical_detectors.py --detectors rank gltr --n-per-group 5
"""
import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "detectors"))

from _common import evaluate_and_report, load_detectrl_x_en  # noqa: E402

from opendetectrl import load_detector  # noqa: E402
from opendetectrl.core.config import (  # noqa: E402
    DEFAULT_BATCH_SIZE, DEFAULT_EVAL_N_PER_GROUP, DEFAULT_MAX_ATTEMPTS,
    DEFAULT_PROXY_MODEL, DEFAULT_SEED, resolve_model_path,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results", "detectors")

# 只需一个代理模型提取特征的统计检测器（与
# opendetectrl.detectors.presets._QWEN_SOURCE 保持镜像）。
# 注意：repreguard 虽同为统计类，但需要 train_data 拟合 RepReader，
# 归入待处理类，不在本脚本范围内。
STATISTICAL_PROXY_ONLY = [
    "log_likelihood", "rank", "log_rank", "entropy", "lrr",
    "dna_gpt", "gecscore", "gpt_who", "gltr", "polish_ratio",
    "text_fluoroscopy", "seqxgpt", "biscope",
]


def _save_fail_result(name: str, error: str, proxy_model: str) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "detector": name,
            "status": "fail",
            "dataset": "detectrl_x / en",
            "proxy_model": proxy_model,
            "error": error,
        }, f, ensure_ascii=False, indent=2)
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy-model", default=DEFAULT_PROXY_MODEL,
                        help="代理（源）模型：本地快照路径或 HF repo id"
                             "（默认 Qwen/Qwen3-4B）")
    parser.add_argument("--detectors", nargs="*", default=None,
                        help="只跑这些检测器（默认：全部 13 个）")
    parser.add_argument("--n-per-group", type=int, default=DEFAULT_EVAL_N_PER_GROUP,
                        help="每个 (domain x model x language x label) "
                             f"组的采样数（默认 {DEFAULT_EVAL_N_PER_GROUP}，2400 条/划分）")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    args = parser.parse_args(argv)
    if args.n_per_group <= 0:
        parser.error("--n-per-group 必须大于 0")
    return args


def main():
    args = parse_args()
    proxy = resolve_model_path(args.proxy_model)
    print(f"Proxy model: {args.proxy_model} -> {proxy}")

    names = args.detectors or STATISTICAL_PROXY_ONLY
    unknown = [n for n in names if n not in STATISTICAL_PROXY_ONLY]
    if unknown:
        print(f"WARNING: 以下检测器不属于本类（仍会尝试运行）: {unknown}")

    # --- 数据只加载一次，全部检测器共享 --------------------------------
    print("=" * 72)
    train_samples, test_samples = load_detectrl_x_en(
        n_per_group=args.n_per_group, seed=args.seed)
    print()

    # --- 逐个检测器 ------------------------------------------------------
    summary = {}
    for name in names:
        print("=" * 72)
        print(f"==== {name} ====")
        t0 = time.time()
        try:
            detector = load_detector(name, model_name=proxy, batch_size=args.batch_size,
                                     seed=args.seed, max_attempts=args.max_attempts)
            result = evaluate_and_report(
                name, detector, train_samples, test_samples,
                note=f"proxy_model={args.proxy_model}",
                methods=["youden", "f1", "fpr_0.1"])
            summary[name] = {
                "status": "pass",
                "auroc": result["metrics"]["youden"]["roc_auc"],
                "elapsed_sec": result["elapsed_sec"],
            }
            print(f"==== {name} PASS ({time.time() - t0:.0f}s) ====")
        except Exception as e:
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
            print(f"==== {name} FAIL  {err} ====")
            traceback.print_exc()
            _save_fail_result(name, err, args.proxy_model)
            summary[name] = {"status": "fail", "error": err}

    # --- 汇总表 -----------------------------------------------------------
    print()
    print("=" * 72)
    print(f"{'detector':<20}{'status':<8}{'AUROC':<8}{'time(s)':<10}")
    print("-" * 72)
    for name, s in summary.items():
        if s["status"] == "pass":
            print(f"{name:<20}{'PASS':<8}{s['auroc']:<8.3f}{s['elapsed_sec']:<10}")
        else:
            print(f"{name:<20}{'FAIL':<8}{'-':<8}{'-':<10}  {s['error'][:60]}")
    n_pass = sum(1 for s in summary.values() if s["status"] == "pass")
    print("=" * 72)
    print(f"SUMMARY: PASS={n_pass}  FAIL={len(summary) - n_pass}  "
          f"(proxy={args.proxy_model})")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_path = os.path.join(RESULTS_DIR, "_statistical_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"proxy_model": args.proxy_model,
                   "n_per_group": args.n_per_group,
                   "batch_size": args.batch_size, "seed": args.seed,
                   "max_attempts": args.max_attempts,
                   "results": summary}, f, ensure_ascii=False, indent=2)
    print(f"Saved: {summary_path}")
    return 0 if n_pass == len(summary) else 1


if __name__ == "__main__":
    sys.exit(main())
