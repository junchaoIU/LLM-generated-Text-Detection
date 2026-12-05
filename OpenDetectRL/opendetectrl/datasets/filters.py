"""Multi-dimensional filtering and cross-dimension evaluation utilities.

These helpers let users slice a list of :class:`DatasetSample` by any
combination of metadata dimensions (language, domain, generator, attack
strategy, text length, refinement operation) and generate leave-one-out
train/test splits for cross-dimension robustness evaluation.
"""
import random
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from ..core.config import DEFAULT_SEED
from .base import DatasetSample

# Fields that can be used as filter / split dimensions.
_DIM_FIELDS = {
    "language": "language",
    "domain": "domain",
    "generator": "generator",
    "category": "category",
    "attack_type": "attack_type",
    "attack_strategy": "attack_strategy",
    "length_bucket": "length_bucket",
    "operation": "operation",
}

# 均等采样的固定默认维度：domain × model(generator) × language。
BALANCE_DIMS = ("domain", "generator", "language")

# 维度别名：用户可用 "model" 指代样本的 "generator" 字段。
_DIM_ALIASES = {"model": "generator"}


def _as_list(val) -> list:
    """Coerce a scalar or iterable to a list."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, set)):
        return list(val)
    return [val]


def filter_samples(
    samples: List[DatasetSample],
    languages: Optional[Union[str, List[str]]] = None,
    domains: Optional[Union[str, List[str]]] = None,
    generators: Optional[Union[str, List[str]]] = None,
    categories: Optional[Union[str, List[str]]] = None,
    attack_types: Optional[Union[str, List[str]]] = None,
    attack_strategies: Optional[Union[str, List[str]]] = None,
    length_buckets: Optional[Union[int, List[int]]] = None,
    operations: Optional[Union[str, List[str]]] = None,
    clean_only: bool = False,
) -> List[DatasetSample]:
    """Filter samples by any combination of metadata dimensions.

    Only non-``None`` filters are applied.  Multiple values in a list are
    OR-combined within a dimension; different dimensions are AND-combined.

    Args:
        languages: Keep samples whose ``language`` matches.
        domains: Keep samples whose ``domain`` matches.
        generators: Keep samples whose ``generator`` matches.
        categories: Keep samples whose ``category`` matches
            (``"hwt"``, ``"hlt"``, ``"lgt"``).
        attack_types: Keep samples whose ``attack_type`` matches.
        attack_strategies: Keep samples whose ``attack_strategy`` matches.
        length_buckets: Keep samples whose ``length_bucket`` matches.
        operations: Keep samples whose ``operation`` matches.
        clean_only: If ``True``, keep only non-attacked samples
            (``attack_type is None``).

    Returns:
        Filtered list of :class:`DatasetSample`.
    """
    filters = {
        "language": _as_list(languages),
        "domain": _as_list(domains),
        "generator": _as_list(generators),
        "category": _as_list(categories),
        "attack_type": _as_list(attack_types),
        "attack_strategy": _as_list(attack_strategies),
        "length_bucket": _as_list(length_buckets),
        "operation": _as_list(operations),
    }

    def _keep(s: DatasetSample) -> bool:
        if clean_only and s.attack_type is not None:
            return False
        for field, allowed in filters.items():
            if not allowed:
                continue
            val = getattr(s, field)
            # If the sample's value is None, it doesn't match any filter
            # (unless None is explicitly in the allowed list).
            if val is None:
                if None not in allowed:
                    return False
                continue
            if val not in allowed:
                return False
        return True

    return [s for s in samples if _keep(s)]


def get_unique_values(
    samples: List[DatasetSample],
    dimension: str,
) -> List:
    """Return sorted unique values for a given dimension.

    Args:
        dimension: One of ``"language"``, ``"domain"``, ``"generator"``,
            ``"category"``, ``"attack_type"``, ``"attack_strategy"``,
            ``"length_bucket"``, ``"operation"``.
    """
    if dimension not in _DIM_FIELDS:
        raise ValueError(
            f"Unknown dimension '{dimension}'. "
            f"Available: {list(_DIM_FIELDS)}"
        )
    vals = {getattr(s, dimension) for s in samples}
    return sorted(v for v in vals if v is not None)


def cross_dim_splits(
    samples: List[DatasetSample],
    dimension: str,
) -> Dict[str, Tuple[List[DatasetSample], List[DatasetSample]]]:
    """Generate leave-one-out train/test splits for cross-dimension evaluation.

    For each unique value ``v`` of ``dimension``, produces a pair:
    ``(train, test)`` where **train** contains all samples whose value ≠ ``v``
    and **test** contains samples whose value == ``v``.

    This enables evaluating how well a detector generalizes to an unseen
    language, domain, generator, attack, etc.

    Args:
        dimension: The dimension to split on.
        samples: Full list of samples.

    Returns:
        Dict mapping each held-out value to ``(train_samples, test_samples)``.

    Example::

        splits = cross_dim_splits(samples, dimension="language")
        for lang, (train, test) in splits.items():
            # train on 7 languages, test on the held-out one
            ...
    """
    if dimension not in _DIM_FIELDS:
        raise ValueError(
            f"Unknown dimension '{dimension}'. "
            f"Available: {list(_DIM_FIELDS)}"
        )
    unique_vals = get_unique_values(samples, dimension)
    splits: Dict[str, Tuple[List[DatasetSample], List[DatasetSample]]] = {}
    for val in unique_vals:
        train = [s for s in samples if getattr(s, dimension) != val]
        test = [s for s in samples if getattr(s, dimension) == val]
        splits[str(val)] = (train, test)
    return splits


# ---------------------------------------------------------------------------
# 均等采样（balanced sampling）
# ---------------------------------------------------------------------------

def _normalize_dim(dim: str) -> str:
    """Resolve dimension aliases (e.g. ``"model"`` -> ``"generator"``)."""
    dim = _DIM_ALIASES.get(dim, dim)
    if dim not in _DIM_FIELDS:
        raise ValueError(
            f"Unknown dimension '{dim}'. Available: "
            f"{sorted(_DIM_FIELDS) + sorted(_DIM_ALIASES)}"
        )
    return dim


def sample_balanced(
    samples: List[DatasetSample],
    dims: Optional[Tuple[str, ...]] = None,
    n_per_group: Optional[int] = None,
    include_label: bool = True,
    seed: int = DEFAULT_SEED,
) -> List[DatasetSample]:
    """按维度组合对样本做均等采样（stratified balanced sampling）。

    将样本按维度取值（默认 ``domain × generator × language``，即
    domain × model × language）分组，从每个组中抽取相同数量的样本，
    避免某些维度组合数量过多导致采样结果失衡。

    Args:
        samples: 待采样的样本列表。
        dims: 均等采样维度，默认为 ``BALANCE_DIMS``
            （``("domain", "generator", "language")``）。
            ``"model"`` 会自动映射到样本的 ``generator`` 字段。
        n_per_group: 每个维度组合抽取的样本数。为 ``None`` 时取最小组大小，
            保证所有组严格等量；若某组样本不足则全部保留。
        include_label: 若为 ``True``（默认），标签也加入分组键，
            每个标签组独立抽取 ``n_per_group`` 条（足量时 human/AI 各半）。
        seed: 随机种子，保证可复现。

    Returns:
        均等采样后的样本列表（已打乱顺序）。

    Example::

        from opendetectrl.datasets import load_dataset, sample_balanced

        ds = load_dataset("detectrl_x")
        samples = ds.load(split="test")
        # 按 domain × model × language（组内再按 human/AI 均分）均等采样
        balanced = sample_balanced(samples, n_per_group=20)
    """
    if dims is None:
        dims = BALANCE_DIMS
    dims = tuple(_normalize_dim(d) for d in dims)

    groups: Dict[Tuple, List[DatasetSample]] = {}
    for s in samples:
        key = tuple(getattr(s, d) for d in dims)
        if include_label:
            key = key + (int(s.label),)
        groups.setdefault(key, []).append(s)

    if not groups:
        return []

    if n_per_group is None:
        n_per_group = min(len(g) for g in groups.values())
    n_per_group = max(int(n_per_group), 0)

    rng = random.Random(seed)
    picked: List[DatasetSample] = []
    for group in groups.values():
        k = min(n_per_group, len(group))
        picked.extend(rng.sample(group, k))
    rng.shuffle(picked)
    return picked


# ---------------------------------------------------------------------------
# Label conversion utilities
# ---------------------------------------------------------------------------

_CATEGORY_TO_BINARY = {"hwt": 0, "hlt": 1, "lgt": 1}
_CATEGORY_TO_TERNARY = {"hwt": 0, "hlt": 1, "lgt": 2}


def to_binary_labels(samples: List[DatasetSample]) -> np.ndarray:
    """Convert sample categories to binary labels.

    HWT → 0 (human), HLT + LGT → 1 (AI).
    Falls back to the existing ``label`` field if ``category`` is missing.
    """
    labels = []
    for s in samples:
        if s.category in _CATEGORY_TO_BINARY:
            labels.append(_CATEGORY_TO_BINARY[s.category])
        else:
            labels.append(s.label)
    return np.asarray(labels, dtype=int)


def to_ternary_labels(samples: List[DatasetSample]) -> np.ndarray:
    """Convert sample categories to ternary labels.

    HWT → 0, HLT → 1, LGT → 2.
    Raises ``ValueError`` if any sample has an unknown category.
    """
    labels = []
    for s in samples:
        if s.category not in _CATEGORY_TO_TERNARY:
            raise ValueError(
                f"Unknown category '{s.category}'. "
                f"Expected one of: {list(_CATEGORY_TO_TERNARY)}"
            )
        labels.append(_CATEGORY_TO_TERNARY[s.category])
    return np.asarray(labels, dtype=int)
