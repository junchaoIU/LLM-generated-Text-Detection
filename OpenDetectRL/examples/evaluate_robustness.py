#!/usr/bin/env python
"""Example: detector x attack robustness matrix on DetectRL-X.

Demonstrates the core OpenDetectRL loop:

1. Load DetectRL-X and draw a language-filtered, balanced sample;
2. Resolve every detector's default kwargs via the shared presets
   (``opendetectrl.detectors.presets.default_detector_kwargs``);
3. Run ``evaluate_robustness`` — each attack is applied once and shared
   across detectors; thresholds are calibrated on the train split;
4. Save the full matrix (JSON) and a human-readable Markdown report.

Usage::

    # 正式默认采样：英文，每组 50 条，train/test 各 2400 条，seed=0
    python examples/evaluate_robustness.py --detectors log_likelihood --attackers char_typo
    # 显式小样本覆盖
    python examples/evaluate_robustness.py \
        --detectors roberta_openai fast_detect_gpt \
        --attackers char_typo word_synonym --languages en --n-per-group 5

Outputs (under ``examples/results`` by default):
    - ``robustness_matrix.json`` — full machine-readable matrix
    - ``robustness_matrix.md``  — AUROC (with drop) + ASR tables
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from opendetectrl import evaluate_robustness, list_attackers, list_detectors
from opendetectrl.core.config import (
    DEFAULT_BATCH_SIZE, DEFAULT_MAX_ATTEMPTS, DEFAULT_PROXY_MODEL,
    DEFAULT_SEED, resolve_model_path,
)
from opendetectrl.datasets import filter_samples, load_dataset, sample_balanced
from opendetectrl.detectors.presets import SKIP_REASONS, default_detector_kwargs
from examples.detectors._common import add_sampling_arguments, normalize_sampling_arguments

# Proxy (source) model for detectors that need one (Qwen3-4B, shared with
# the other examples; see examples/evaluate_detectrl_x.py).
PROXY_MODEL_REPO = DEFAULT_PROXY_MODEL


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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detectors", nargs="*", default=None,
                        help="Detector names to evaluate (default: all)")
    parser.add_argument("--attackers", nargs="*", default=None,
                        help="Attacker names to evaluate (default: all)")
    add_sampling_arguments(parser)
    parser.add_argument("--calibrate", default="youden",
                        help="Threshold calibration method: youden / f1 / eer / fpr_X.X")
    parser.add_argument("--target-fpr", type=float, default=0.01,
                        help="FPR level of the tpr_at_fpr metric")
    parser.add_argument("--attack-human-too", action="store_true",
                        help="Attack every test text (default: AI texts only)")
    parser.add_argument("--output-dir", default=os.path.join(
        os.path.dirname(__file__), "results"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    return normalize_sampling_arguments(parser, parser.parse_args(argv))


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    qwen = resolve_model_path(PROXY_MODEL_REPO)
    print(f"Proxy model: {PROXY_MODEL_REPO} -> {qwen}")

    # --- Load DetectRL-X ----------------------------------------------------
    print("=" * 72)
    print("Loading DetectRL-X ...")
    ds = load_dataset("detectrl_x")
    train_all = ds.load(split="train")
    test_all = ds.load(split="test")
    if args.languages:
        train_all = filter_samples(train_all, languages=args.languages)
        test_all = filter_samples(test_all, languages=args.languages)
        print(f"  filtered to languages={args.languages}: "
              f"train={len(train_all)}, test={len(test_all)}")
    if args.n_per_group is not None:
        train_samples = sample_balanced(
            train_all, n_per_group=args.n_per_group, seed=args.seed)
        test_samples = sample_balanced(
            test_all, n_per_group=args.n_per_group, seed=args.seed)
    else:
        train_samples = subsample_balanced(train_all, args.max_train, args.seed)
        test_samples = subsample_balanced(test_all, args.max_test, args.seed)
    print(f"  train={len(train_samples)} (of {len(train_all)}), "
          f"test={len(test_samples)} (of {len(test_all)})")

    train_texts = [s.text for s in train_samples]
    train_labels = [s.label for s in train_samples]
    test_texts = [s.text for s in test_samples]
    test_labels = [s.label for s in test_samples]

    # --- Resolve components ---------------------------------------------------
    available_attackers = set(list_attackers())
    requested = args.attackers or sorted(available_attackers)
    attackers = [a for a in requested if a in available_attackers]
    unknown = sorted(set(requested) - available_attackers)
    if unknown:
        print(f"  WARNING: unknown attackers skipped: {unknown}")

    # Build detector kwargs from the shared presets; skip non-runnable ones.
    detector_kwargs = {}
    requested_detectors = args.detectors or list_detectors()
    for name in requested_detectors:
        kwargs = default_detector_kwargs(name, proxy_model=qwen)
        if kwargs is None:
            print(f"  SKIP detector {name}: {SKIP_REASONS.get(name)}")
            continue
        kwargs.update(batch_size=args.batch_size, seed=args.seed,
                      max_attempts=args.max_attempts)
        detector_kwargs[name] = kwargs
    detectors = list(detector_kwargs.keys())
    if not detectors:
        print("ERROR: no runnable detector requested.")
        return 1

    # --- Run the matrix --------------------------------------------------
    print("=" * 72)
    print(f"Evaluating {len(detectors)} detector(s) x {len(attackers)} attack(s)")
    matrix = evaluate_robustness(
        detectors=detectors,
        attackers=attackers,
        test_texts=test_texts,
        test_labels=test_labels,
        train_texts=train_texts,
        train_labels=train_labels,
        detector_kwargs=detector_kwargs,
        calibrate_method=args.calibrate,
        target_fpr=args.target_fpr,
        attack_human_too=args.attack_human_too,
        on_error="continue",
        verbose=True,
    )

    # --- Summary -----------------------------------------------------------
    print("=" * 72)
    print("Matrix summary (most effective attack per detector):")
    for det in matrix.detectors:
        best = matrix.most_effective_attack(det)
        if best is None:
            print(f"  {det}: no successful attack cell")
        else:
            print(f"  {det}: {best[0]}  (AUROC drop={best[1]:+.3f})")
    print(matrix.render_markdown())

    # --- Save reports --------------------------------------------------------
    json_path = matrix.save(os.path.join(args.output_dir, "robustness_matrix.json"))
    md_path = os.path.join(args.output_dir, "robustness_matrix.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(matrix.render_markdown())
    print(f"\nSaved: {json_path}\nSaved: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())