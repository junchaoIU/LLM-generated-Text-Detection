#!/usr/bin/env python
"""Test all registered detectors on a small DetectRL-X subset.

Groups detectors by category and reports success/failure per detector.
Uses a small English-only subset (20 samples) for speed. All detectors
that need an LM use the Qwen3-4B proxy model, wired through
:func:`opendetectrl.detectors.presets.default_detector_kwargs`.
"""
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from opendetectrl import load_detector, list_detectors
from opendetectrl.core.config import DEFAULT_PROXY_MODEL, resolve_model_path
from opendetectrl.datasets import load_dataset
from opendetectrl.detectors.presets import default_detector_kwargs

#: Local snapshot of the Qwen3-4B proxy (falls back to the repo id).
PROXY_MODEL = resolve_model_path(DEFAULT_PROXY_MODEL)


def main():
    print(f"Proxy model: {DEFAULT_PROXY_MODEL} -> {PROXY_MODEL}")
    # Load a small English subset from DetectRL-X
    print("=" * 70)
    print("Loading DetectRL-X (English, 20 samples) ...")
    print("=" * 70)
    ds = load_dataset("detectrl_x")
    samples = ds.load(split="test", max_samples=200)
    en_samples = [s for s in samples if s.language == "en"][:20]
    texts = [s.text for s in en_samples]
    labels = [s.label for s in en_samples]
    print(f"Loaded {len(en_samples)} English test samples\n")

    all_detectors = list_detectors()
    print(f"Testing {len(all_detectors)} detectors:\n")

    results = {"pass": [], "fail": [], "skip": []}

    for name in all_detectors:
        print(f"{'─' * 50}")
        print(f"[{name}]")
        t0 = time.time()
        try:
            kwargs = _get_kwargs(name)
            if kwargs is None:
                print("  SKIP: requires special config (not testable without args)")
                results["skip"].append(name)
                continue

            detector = load_detector(name, **kwargs)
            scores = detector.score(texts)
            elapsed = time.time() - t0
            n_scores = len(scores)
            # Find one human and one AI sample for quick comparison
            ai_idx = labels.index(1) if 1 in labels else 0
            human_idx = labels.index(0) if 0 in labels else 0
            ai_scores = scores[ai_idx]
            human_scores = scores[human_idx]
            print(f"  PASS ({elapsed:.1f}s)  n={n_scores}  "
                  f"human_score={human_scores:.4f}  ai_score={ai_scores:.4f}")
            results["pass"].append(name)
        except Exception as e:
            elapsed = time.time() - t0
            err_short = str(e).split("\n")[0][:120]
            print(f"  FAIL ({elapsed:.1f}s)  {type(e).__name__}: {err_short}")
            results["fail"].append((name, f"{type(e).__name__}: {err_short}"))

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"  PASS: {len(results['pass'])}")
    print(f"  FAIL: {len(results['fail'])}")
    print(f"  SKIP: {len(results['skip'])}")

    if results["pass"]:
        print("\n  [PASS]")
        for d in results["pass"]:
            print(f"    + {d}")

    if results["fail"]:
        print("\n  [FAIL]")
        for d, err in results["fail"]:
            print(f"    x {d}: {err}")

    if results["skip"]:
        print("\n  [SKIP]")
        for d in results["skip"]:
            print(f"    - {d}")

    return 0 if not results["fail"] else 1


def _get_kwargs(name: str):
    """Return kwargs for detectors (Qwen3-4B proxy), or None to skip."""
    return default_detector_kwargs(name, proxy_model=PROXY_MODEL)


if __name__ == "__main__":
    sys.exit(main())
