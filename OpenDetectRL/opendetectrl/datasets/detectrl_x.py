"""DetectRL-X: Multilingual LLM-Generated Text Detection Benchmark.

Paper: Wu et al., "DetectRL-X: Towards Reliable Multilingual and Real-World
LLM-Generated Text Detection", ACL 2026.

HF Hub: https://huggingface.co/datasets/WUJUNCHAO/DetectRL-X

The dataset covers 8 languages, 6 domains, 4 LLMs, and 11+ rewriting
strategies (paraphrase / perturbation / structure-level / general).

This loader reads the pre-converted unified JSONL format produced by
``scripts/convert/convert_detectrl_x.py``.
"""
import os
import random
from typing import List, Optional

from ._io import read_jsonl
from .base import BaseDataset, DatasetSample
from .registry import register_dataset


@register_dataset
class DetectRLXDataset(BaseDataset):
    """DetectRL-X multilingual detection benchmark.

    Loads from the pre-converted unified JSONL format.  If the converted
    files do not exist, run the conversion script first::

        python scripts/convert/convert_detectrl_x.py

    Args:
        cache_dir: Directory for converted JSONL files
            (default: ``~/.cache/opendetectrl/datasets/detectrl_x``).
        subset: ``"binary"`` (human vs. AI) or ``"ternary"``
            (human vs. AI vs. refined).  Default: ``"binary"``.
        split: Default split to return (``"train"``, ``"test"``, or
            ``"all"``).  Can be overridden per ``load()`` call.

    Supported evaluation dimensions (via ``filter_samples``):
        - Cross-Language (8 languages)
        - Cross-Domain (6 domains)
        - Cross-Generator (4 LLMs)
        - Cross-Paraphrase (4 paraphrase attacks)
        - Cross-Perturbation (4 perturbation attacks)
        - Cross-Length (64 / 128 / 256 / 512 tokens)
        - Cross-Operation (polishing / expanding / condensing)
        - Ternary classification (HWT / HLT / LGT)
    """

    name = "detectrl_x"
    domain = "multi"
    source_models = ["deepseek-v3", "gemini-2.5-flash", "gpt-4o", "qwen-max"]
    languages = ["ar", "zh", "en", "fr", "de", "pt", "ru", "es"]
    cache_subdir = "detectrl_x"

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        subset: str = "binary",
        **kwargs,
    ):
        super().__init__(cache_dir=cache_dir, **kwargs)
        if subset not in ("binary", "ternary"):
            raise ValueError(f"subset must be 'binary' or 'ternary', got '{subset}'")
        self.subset = subset

    def _file_path(self) -> str:
        return os.path.join(self.cache_dir, f"detectrl_x_{self.subset}.jsonl")

    def load(
        self, split: str = "all", max_samples: Optional[int] = None
    ) -> List[DatasetSample]:
        """Load DetectRL-X samples from the unified JSONL file.

        Args:
            split: ``"train"``, ``"test"``, or ``"all"``.
            max_samples: If given, randomly subsample to this many.

        Returns:
            List of :class:`DatasetSample`.
        """
        path = self._file_path()
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Converted DetectRL-X data not found at {path}.\n"
                "Run the conversion script first:\n"
                "  python scripts/convert/convert_detectrl_x.py"
            )

        samples = read_jsonl(path)

        if split != "all":
            samples = [
                s for s in samples
                if s.metadata.get("split", "test") == split
            ]

        if max_samples is not None and len(samples) > max_samples:
            rng = random.Random(42)
            samples = rng.sample(samples, max_samples)

        return samples
