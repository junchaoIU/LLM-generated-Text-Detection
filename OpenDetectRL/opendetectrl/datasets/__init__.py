"""Dataset loaders for AI-generated text detection benchmarks."""
from ._io import iter_jsonl, read_jsonl, write_jsonl
from .base import DEFAULT_CACHE_ROOT, BaseDataset, DatasetSample
from .cheat import CHEATDataset
from .detectrl_x import DetectRLXDataset
from .filters import (
    BALANCE_DIMS,
    cross_dim_splits,
    filter_samples,
    get_unique_values,
    sample_balanced,
    to_binary_labels,
    to_ternary_labels,
)
from .registry import get_dataset_info, list_datasets, load_dataset, register_dataset

__all__ = [
    "DatasetSample",
    "BaseDataset",
    "CHEATDataset",
    "DetectRLXDataset",
    "DEFAULT_CACHE_ROOT",
    "register_dataset",
    "load_dataset",
    "list_datasets",
    "get_dataset_info",
    "read_jsonl",
    "write_jsonl",
    "iter_jsonl",
    "filter_samples",
    "cross_dim_splits",
    "get_unique_values",
    "sample_balanced",
    "BALANCE_DIMS",
    "to_binary_labels",
    "to_ternary_labels",
]
