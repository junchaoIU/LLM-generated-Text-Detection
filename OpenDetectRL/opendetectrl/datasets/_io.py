"""Shared I/O helpers for reading/writing unified-format datasets."""
import json
import os
from typing import Iterator, List

from .base import DatasetSample


def write_jsonl(samples: List[DatasetSample], path: str) -> None:
    """Write samples to a JSONL file (one JSON object per line)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[DatasetSample]:
    """Read a JSONL file into a list of ``DatasetSample``."""
    samples: List[DatasetSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(DatasetSample.from_dict(json.loads(line)))
    return samples


def iter_jsonl(path: str) -> Iterator[DatasetSample]:
    """Lazily iterate over a JSONL file (memory-efficient for large datasets)."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield DatasetSample.from_dict(json.loads(line))
