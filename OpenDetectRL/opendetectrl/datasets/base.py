"""Dataset abstractions for AI-generated text detection.

Provides a unified ``BaseDataset`` interface and ``DatasetSample`` dataclass
so that detectors and evaluators can consume any benchmark dataset
through the same API.
"""
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..core.config import DATASET_CACHE_ROOT, DEFAULT_SEED


# Default cache root — also used as HF download cache location.
DEFAULT_CACHE_ROOT = DATASET_CACHE_ROOT


@dataclass
class DatasetSample:
    """A single sample from a detection dataset.

    Attributes:
        text: The text content to be classified.
        label: 0 = human-written, 1 = AI-generated (binary).
        language: ISO language code (``"en"``, ``"zh"``, ``"ar"``, ...).
        domain: Text domain (``"academic"``, ``"news"``, ``"novel"``, ...).
        generator: Source LLM name (``"gpt-4o"``, ``"chatgpt"``, ...).
            ``"human"`` for human-written texts.
        category: Text provenance category.
            ``"hwt"`` (human-written), ``"hlt"`` (human + LLM-refined),
            ``"lgt"`` (LLM-generated).  Enables ternary classification.
        attack_type: ``"paraphrase"`` or ``"perturbation"`` (``None`` if clean).
        attack_strategy: Specific attack name
            (``"dipper"``, ``"back_translation"``, ``"char_insert"``, ...).
        length_bucket: Token-length granularity (64, 128, 256, 512, ...).
        operation: Refinement operation
            (``"polishing"``, ``"expanding"``, ``"condensing"``).
        metadata: Extra info (id, source_file, ...).
    """

    text: str
    label: int  # 0 = human, 1 = AI
    language: str = "en"
    domain: str = "unknown"
    generator: str = "unknown"
    category: str = "hwt"  # hwt / hlt / lgt
    attack_type: Optional[str] = None
    attack_strategy: Optional[str] = None
    length_bucket: Optional[int] = None
    operation: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (for JSONL / Parquet storage)."""
        return {
            "text": self.text,
            "label": self.label,
            "language": self.language,
            "domain": self.domain,
            "generator": self.generator,
            "category": self.category,
            "attack_type": self.attack_type,
            "attack_strategy": self.attack_strategy,
            "length_bucket": self.length_bucket,
            "operation": self.operation,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "DatasetSample":
        """Deserialize from a plain dict (JSONL / Parquet row)."""
        return cls(
            text=row["text"],
            label=int(row["label"]),
            language=row.get("language", "en"),
            domain=row.get("domain", "unknown"),
            generator=row.get("generator", "unknown"),
            category=row.get("category", "hwt" if int(row["label"]) == 0 else "lgt"),
            attack_type=row.get("attack_type"),
            attack_strategy=row.get("attack_strategy"),
            length_bucket=row.get("length_bucket"),
            operation=row.get("operation"),
            metadata=row.get("metadata", {}),
        )


class BaseDataset(ABC):
    """Abstract base class for detection benchmark datasets.

    Subclasses must implement :meth:`load` which returns a list of
    :class:`DatasetSample`.

    Class attributes:
        name: Short identifier for the registry.
        domain: Default text domain.
        source_models: List of LLM names that generated the AI samples.
        languages: List of language codes.
        cache_subdir: Sub-directory name under the cache root.
    """

    name: str = "base"
    domain: str = "unknown"
    source_models: List[str] = []
    languages: List[str] = ["en"]
    cache_subdir: str = ""

    def __init__(self, cache_dir: Optional[str] = None, **kwargs):
        if cache_dir is None:
            cache_dir = os.path.join(DEFAULT_CACHE_ROOT, self.cache_subdir or self.name)
        self.cache_dir = cache_dir
        self.kwargs = kwargs

    @abstractmethod
    def load(self, split: str = "test", max_samples: Optional[int] = None) -> List[DatasetSample]:
        """Load dataset samples.

        Args:
            split: ``"train"``, ``"test"``, or ``"all"``.
            max_samples: If given, randomly subsample to this many samples.

        Returns:
            List of :class:`DatasetSample`.
        """
        ...

    def load_texts_labels(
        self, split: str = "test", max_samples: Optional[int] = None
    ) -> tuple:
        """Convenience: return ``(texts, labels)`` instead of samples."""
        samples = self.load(split=split, max_samples=max_samples)
        texts = [s.text for s in samples]
        labels = [s.label for s in samples]
        return texts, labels

    def load_balanced(
        self,
        split: str = "test",
        dims: Optional[tuple] = None,
        n_per_group: Optional[int] = None,
        include_label: bool = True,
        seed: int = DEFAULT_SEED,
    ) -> List[DatasetSample]:
        """加载 split 并按维度组合均等采样。

        默认按 ``domain × generator(model) × language`` 分组等量抽取，
        见 :func:`opendetectrl.datasets.filters.sample_balanced`。

        Args:
            split: ``"train"`` / ``"test"`` / ``"all"``。
            dims: 均等采样维度，默认 ``BALANCE_DIMS``
                （``("domain", "generator", "language")``）。
            n_per_group: 每个维度组合抽取的样本数；``None`` 时取最小组大小。
            include_label: 标签加入分组键，每个标签组独立采样（默认 ``True``）。
            seed: 随机种子。

        Returns:
            均等采样后的样本列表。
        """
        # 延迟导入，避免 base <-> filters 循环依赖。
        from .filters import sample_balanced

        samples = self.load(split=split)
        return sample_balanced(
            samples,
            dims=dims,
            n_per_group=n_per_group,
            include_label=include_label,
            seed=seed,
        )
