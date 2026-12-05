#!/usr/bin/env python
"""Convert the original CHEAT dataset to OpenDetectRL's unified JSONL format.

Downloads the four original JSONL files from the CHEAT GitHub repo, maps each
record to a ``DatasetSample`` with structured metadata fields, and saves the
result as ``cheat_all.jsonl`` in the local cache directory.

Usage::

    python scripts/convert/convert_cheat.py [--cache-dir DIR]

The output is stored at ``~/.cache/opendetectrl/datasets/cheat/`` by default
(same path the framework later reads from).
"""
import argparse
import json
import os
import sys
import urllib.request

# Make the package importable when running this script directly.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

REPO_URL = "https://raw.githubusercontent.com/botianzhe/CHEAT/main/data"

FILES = {
    "human": "ieee-init.jsonl",
    "generation": "ieee-chatgpt-generation.jsonl",
    "polish": "ieee-chatgpt-polish.jsonl",
    "fusion": "ieee-chatgpt-fusion.jsonl",
}


def _download_file(filename: str, cache_dir: str) -> str:
    path = os.path.join(cache_dir, "raw", filename)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"{REPO_URL}/{filename}"
    print(f"  Downloading {filename} ...")
    urllib.request.urlretrieve(url, path)
    return path


def _read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _extract_text(item: dict) -> str:
    for key in ("abstract", "text", "content", "body"):
        if key in item and item[key]:
            return item[key]
    return " ".join(str(v) for v in item.values() if isinstance(v, str))


def convert(cache_dir: str) -> str:
    """Convert CHEAT to unified format. Returns the output file path."""
    os.makedirs(cache_dir, exist_ok=True)

    all_samples = []

    # --- Human-written (HWT) ---
    print("[1/4] Processing human-written abstracts ...")
    raw_path = _download_file(FILES["human"], cache_dir)
    for i, item in enumerate(_read_jsonl(raw_path)):
        all_samples.append({
            "text": _extract_text(item),
            "label": 0,
            "language": "en",
            "domain": "academic",
            "generator": "human",
            "category": "hwt",
            "attack_type": None,
            "attack_strategy": None,
            "length_bucket": None,
            "operation": None,
            "metadata": {"id": item.get("id", i), "subset": "human"},
        })

    # --- ChatGPT fully generated (LGT) ---
    print("[2/4] Processing ChatGPT-generated abstracts ...")
    raw_path = _download_file(FILES["generation"], cache_dir)
    for i, item in enumerate(_read_jsonl(raw_path)):
        all_samples.append({
            "text": _extract_text(item),
            "label": 1,
            "language": "en",
            "domain": "academic",
            "generator": "chatgpt",
            "category": "lgt",
            "attack_type": None,
            "attack_strategy": None,
            "length_bucket": None,
            "operation": None,
            "metadata": {"id": item.get("id", i), "subset": "generation"},
        })

    # --- ChatGPT polished (HLT, operation=polishing) ---
    print("[3/4] Processing ChatGPT-polished abstracts ...")
    raw_path = _download_file(FILES["polish"], cache_dir)
    for i, item in enumerate(_read_jsonl(raw_path)):
        all_samples.append({
            "text": _extract_text(item),
            "label": 1,
            "language": "en",
            "domain": "academic",
            "generator": "chatgpt",
            "category": "hlt",
            "attack_type": None,
            "attack_strategy": None,
            "length_bucket": None,
            "operation": "polishing",
            "metadata": {"id": item.get("id", i), "subset": "polish"},
        })

    # --- ChatGPT fusion (HLT, operation=fusion) ---
    print("[4/4] Processing ChatGPT-fusion abstracts ...")
    raw_path = _download_file(FILES["fusion"], cache_dir)
    for i, item in enumerate(_read_jsonl(raw_path)):
        all_samples.append({
            "text": _extract_text(item),
            "label": 1,
            "language": "en",
            "domain": "academic",
            "generator": "chatgpt",
            "category": "hlt",
            "attack_type": None,
            "attack_strategy": None,
            "length_bucket": None,
            "operation": "fusion",
            "metadata": {"id": item.get("id", i), "subset": "fusion"},
        })

    # --- Save as JSONL ---
    out_path = os.path.join(cache_dir, "cheat_all.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\nDone! {len(all_samples)} samples → {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert CHEAT to OpenDetectRL format")
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Output cache directory (default: ~/.cache/opendetectrl/datasets/cheat)",
    )
    args = parser.parse_args()

    from opendetectrl.datasets.base import DEFAULT_CACHE_ROOT

    cache_dir = args.cache_dir or os.path.join(DEFAULT_CACHE_ROOT, "cheat")
    convert(cache_dir)
