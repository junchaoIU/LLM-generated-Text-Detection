#!/usr/bin/env python
"""Convert DetectRL-X from HuggingFace to OpenDetectRL's unified JSONL format.

DetectRL-X is organized as Binary / Ternary subsets, each with multiple
strategy JSON files (e.g. ``binary_general_open.json``).  Each JSON record
contains paired human/LLM texts plus metadata (lang, model, split, domain).

This script:
1. Downloads strategy files from ``WUJUNCHAO/DetectRL-X`` on HF Hub.
2. Expands each record into 2 (Binary) or 3 (Ternary) DatasetSamples.
3. Saves unified JSONL files to the local cache directory.

Since the train split is identical across strategy files, only the first
downloaded file's train samples are kept; subsequent files contribute only
test-split samples to avoid duplication.

Usage::

    python scripts/convert/convert_detectrl_x.py [--cache-dir DIR] [--subsets Binary Ternary] [--strategies general general_64]

If no ``--strategies`` is given, all available strategies are converted.
"""
import argparse
import json
import os
import sys
from typing import Dict, Iterator, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

# All publicly available strategy files (without the _open.json suffix).
BINARY_STRATEGIES = [
    "general", "general_64", "general_128", "general_256", "general_512",
    "backtranslation", "encoder_paraphrasing", "decoder_paraphrasing",
    "seq2seq_paraphrasing",
    "character_deletion", "character_insertion", "character_substitution",
    "zero_width_insertion",
    "condensing", "expanding", "polishing",
]

TERNARY_STRATEGIES = [
    "general", "general_64", "general_128", "general_256", "general_512",
    "backtranslation", "encoder_paraphrasing", "decoder_paraphrasing",
    "seq2seq_paraphrasing",
    "character_deletion", "character_insertion", "character_substitution",
    "zero_width_insertion",
    "condensing", "expanding",
    # Note: polishing is Binary-only per the dataset card.
]

# Map strategy names to attack_type and attack_strategy.
STRATEGY_META: Dict[str, Dict] = {
    "general":              {"attack_type": None,          "attack_strategy": None,                  "length_bucket": None},
    "general_64":           {"attack_type": None,          "attack_strategy": None,                  "length_bucket": 64},
    "general_128":          {"attack_type": None,          "attack_strategy": None,                  "length_bucket": 128},
    "general_256":          {"attack_type": None,          "attack_strategy": None,                  "length_bucket": 256},
    "general_512":          {"attack_type": None,          "attack_strategy": None,                  "length_bucket": 512},
    "backtranslation":      {"attack_type": "paraphrase",  "attack_strategy": "back_translation",    "length_bucket": None},
    "encoder_paraphrasing": {"attack_type": "paraphrase",  "attack_strategy": "encoder_paraphrasing","length_bucket": None},
    "decoder_paraphrasing":  {"attack_type": "paraphrase",  "attack_strategy": "decoder_paraphrasing","length_bucket": None},
    "seq2seq_paraphrasing":  {"attack_type": "paraphrase",  "attack_strategy": "seq2seq_paraphrasing","length_bucket": None},
    "character_deletion":   {"attack_type": "perturbation","attack_strategy": "char_deletion",      "length_bucket": None},
    "character_insertion":  {"attack_type": "perturbation","attack_strategy": "char_insertion",     "length_bucket": None},
    "character_substitution":{"attack_type": "perturbation","attack_strategy": "char_substitution",  "length_bucket": None},
    "zero_width_insertion": {"attack_type": "perturbation","attack_strategy": "zero_width_insertion","length_bucket": None},
    "condensing":           {"attack_type": None,          "attack_strategy": None,                  "length_bucket": None, "operation": "condensing"},
    "expanding":            {"attack_type": None,          "attack_strategy": None,                  "length_bucket": None, "operation": "expanding"},
    "polishing":            {"attack_type": None,          "attack_strategy": None,                  "length_bucket": None, "operation": "polishing"},
}

# Normalized language codes.
LANG_MAP = {
    "arabic": "ar", "chinese": "zh", "english": "en", "french": "fr",
    "german": "de", "portuguese": "pt", "russian": "ru", "spanish": "es",
}

HF_REPO = "WUJUNCHAO/DetectRL-X"


def _hf_url(subset: str, strategy: str) -> str:
    """Build the HF Hub raw URL for a strategy file."""
    prefix = "binary" if subset == "Binary" else "trinary"
    filename = f"{prefix}_{strategy}_open.json"
    return f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{subset}/{filename}"


def _download_json(subset: str, strategy: str, cache_dir: str) -> str:
    """Download a strategy JSON file if not cached. Returns local path."""
    prefix = "binary" if subset == "Binary" else "trinary"
    filename = f"{prefix}_{strategy}_open.json"
    path = os.path.join(cache_dir, "raw", subset, filename)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import urllib.request

    url = _hf_url(subset, strategy)
    print(f"  Downloading {subset}/{filename} ...")
    urllib.request.urlretrieve(url, path)
    return path


def _iter_records(path: str) -> Iterator[dict]:
    """Yield JSON records from a strategy file (streaming)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        yield item


def _make_sample(
    text: str,
    label: int,
    category: str,
    record: dict,
    strategy: str,
    meta: Dict,
    sample_id: int,
) -> dict:
    """Build a unified-format sample dict."""
    lang = LANG_MAP.get(record.get("lang", ""), record.get("lang", "unknown"))
    domain = (record.get("domain") or "unknown").lower()
    generator = record.get("model", "unknown")
    split = record.get("split", "test")
    op = meta.get("operation")
    return {
        "text": text,
        "label": label,
        "language": lang,
        "domain": domain,
        "generator": generator,
        "category": category,
        "attack_type": meta["attack_type"],
        "attack_strategy": meta["attack_strategy"],
        "length_bucket": meta["length_bucket"],
        "operation": op,
        "metadata": {
            "id": sample_id,
            "split": split,
            "strategy": strategy,
            "subset": "binary" if category != "hlt" or op is None else "ternary",
        },
    }


def convert_subset(
    subset: str,
    strategies: List[str],
    cache_dir: str,
) -> str:
    """Convert one subset (Binary / Ternary) to unified JSONL.

    Returns the output file path.
    """
    is_ternary = subset == "Ternary"
    out_path = os.path.join(cache_dir, f"detectrl_x_{'ternary' if is_ternary else 'binary'}.jsonl")
    total = 0

    with open(out_path, "w", encoding="utf-8") as out_f:
        for strat in strategies:
            meta = STRATEGY_META.get(strat, {
                "attack_type": None, "attack_strategy": None,
                "length_bucket": None, "operation": None,
            })
            print(f"  [{subset}] Processing strategy: {strat}")

            raw_path = _download_json(subset, strat, cache_dir)
            sample_id = 0

            for record in _iter_records(raw_path):
                split = record.get("split", "test")
                # 训练记录跨策略相同，仅保留第一个策略中的 train。
                if split == "train":
                    if strat != strategies[0]:
                        # Skip train for non-first strategies (already saved).
                        sample_id += 1
                        continue

                # --- HWT sample ---
                hwt_text = record.get("human_written_text", "")
                if hwt_text:
                    out_f.write(json.dumps(_make_sample(
                        hwt_text, 0, "hwt", record, strat, meta, sample_id,
                    ), ensure_ascii=False) + "\n")
                    total += 1

                # --- LGT sample ---
                lgt_text = record.get("llm_generated_text", "")
                if lgt_text:
                    out_f.write(json.dumps(_make_sample(
                        lgt_text, 1, "lgt", record, strat, meta, sample_id,
                    ), ensure_ascii=False) + "\n")
                    total += 1

                # --- HLT sample (Ternary only) ---
                if is_ternary:
                    hlt_text = record.get("llm_refined_text", "")
                    if hlt_text:
                        out_f.write(json.dumps(_make_sample(
                            hlt_text, 1, "hlt", record, strat, meta, sample_id,
                        ), ensure_ascii=False) + "\n")
                        total += 1

                sample_id += 1

    print(f"\n  [{subset}] {total} samples -> {out_path}")
    return out_path


def convert(cache_dir: str, subsets: List[str], strategies: Optional[List[str]] = None):
    """Convert DetectRL-X to unified format."""
    os.makedirs(cache_dir, exist_ok=True)

    for subset in subsets:
        if subset == "Binary":
            strats = strategies or BINARY_STRATEGIES
        else:
            strats = strategies or TERNARY_STRATEGIES
        convert_subset(subset, strats, cache_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert DetectRL-X to OpenDetectRL format")
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Output cache directory (default: ~/.cache/opendetectrl/datasets/detectrl_x)",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["Binary"],
        choices=["Binary", "Ternary"],
        help="Which subsets to convert (default: Binary only; Ternary is ~18GB)",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="Specific strategies to convert (default: all)",
    )
    args = parser.parse_args()

    from opendetectrl.datasets.base import DEFAULT_CACHE_ROOT

    cache_dir = args.cache_dir or os.path.join(DEFAULT_CACHE_ROOT, "detectrl_x")
    convert(cache_dir, args.subsets, args.strategies)
