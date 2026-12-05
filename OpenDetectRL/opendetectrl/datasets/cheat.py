"""CHEAT: A Large-scale Dataset for Detecting CHatGPT-writtEn AbsTracts
(Yu et al., IEEE TBD 2025).

Official repo: https://github.com/botianzhe/CHEAT

Dataset structure (unified OpenDetectRL format):
- ``cheat_all.jsonl``: all samples with structured metadata.

Categories: HWT (human), LGT (ChatGPT generation), HLT (polish / fusion).
Domain: academic (IEEE abstracts). Language: English.
"""
import os
import random
from typing import List, Optional

from ._io import read_jsonl
from .base import BaseDataset, DatasetSample
from .registry import register_dataset


@register_dataset
class CHEATDataset(BaseDataset):
    """CHEAT: ChatGPT-written academic abstract detection dataset.

    Loads from the pre-converted unified JSONL format.  If the converted
    file does not exist yet, run the conversion script first::

        python scripts/convert/convert_cheat.py

    Args:
        cache_dir: Directory for the converted JSONL file
            (default: ``~/.cache/opendetectrl/datasets/cheat``).
        subsets: Which AI subsets to include: ``"generation"``,
            ``"polish"``, ``"fusion"`` (default: all).

    The dataset pairs human-written IEEE abstracts with ChatGPT-generated,
    polished, and hybrid-fusion versions. Each human abstract has a
    corresponding AI version.
    """

    name = "cheat"
    domain = "academic"
    source_models = ["chatgpt"]
    languages = ["en"]
    cache_subdir = "cheat"

    _SUBSET_TO_OPERATION = {
        "generation": None,     # LGT — fully generated
        "polish": "polishing",  # HLT — refined
        "fusion": "fusion",     # HLT — refined
    }

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        subsets: Optional[List[str]] = None,
        **kwargs,
    ):
        super().__init__(cache_dir=cache_dir, **kwargs)
        self.subsets = subsets or ["generation", "polish", "fusion"]

    def _file_path(self, split: str) -> str:
        """Return the JSONL file path for a given split."""
        # CHEAT has no official train/test split; everything is in cheat_all.jsonl.
        return os.path.join(self.cache_dir, "cheat_all.jsonl")

    def load(
        self, split: str = "all", max_samples: Optional[int] = None
    ) -> List[DatasetSample]:
        """Load CHEAT dataset samples from the unified JSONL file.

        Args:
            split: ``"all"`` returns all samples. CHEAT does not have an
                official train/test split; ``"train"`` and ``"test"`` each
                return the full dataset (use ``max_samples`` for subsampling).
            max_samples: If given, randomly subsample to at most this many
                total samples (balanced across human/AI).

        Returns:
            List of :class:`DatasetSample`.
        """
        path = self._file_path(split)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Converted CHEAT data not found at {path}.\n"
                "Run the conversion script first:\n"
                "  python scripts/convert/convert_cheat.py"
            )

        all_samples = read_jsonl(path)

        # Filter by subset if specified
        allowed_subsets = {"human"} | set(self.subsets)
        all_samples = [
            s for s in all_samples
            if s.metadata.get("subset", "human") in allowed_subsets
        ]

        # Subsample if needed
        if max_samples is not None and len(all_samples) > max_samples:
            rng = random.Random(42)
            # Balance: half human, half AI
            human = [s for s in all_samples if s.label == 0]
            ai = [s for s in all_samples if s.label == 1]
            n_per_class = max_samples // 2
            human = rng.sample(human, min(n_per_class, len(human)))
            ai = rng.sample(ai, min(max_samples - len(human), len(ai)))
            all_samples = human + ai

        return all_samples
