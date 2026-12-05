"""Core abstractions: ``DetectionResult`` and ``BaseDetector``."""
import math
import random
from functools import wraps
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import DEFAULT_BATCH_SIZE, DEFAULT_MAX_ATTEMPTS, DEFAULT_SEED


def seed_everything(seed: int) -> None:
    """统一设置 Python、NumPy 及已安装的 PyTorch（含 CUDA）的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        # torch 是可选依赖，轻量检测器仍应能初始化和打分。
        return
    torch.manual_seed(seed)


@dataclass
class DetectionResult:
    """Standardized output of a detector for a single text."""

    #: Higher = more likely AI-generated.
    score: float
    #: "ai" or "human".
    label: str
    #: Confidence in the label, in [0, 1].
    confidence: float = 0.0
    #: Detector-specific extra info (e.g. avg_log_likelihood, mean_curvature).
    metadata: Dict = field(default_factory=dict)


class BaseDetector(ABC):
    """Base class for all detectors.

    Subclasses must implement :meth:`score`. By convention the returned score
    is normalized so that **higher = more likely AI-generated**, regardless of
    the detector's internal signal direction.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        implementation = cls.__dict__.get("score")
        if implementation is None or getattr(implementation, "__isabstractmethod__", False):
            return

        @wraps(implementation)
        def score(self, texts):
            # 一次完整打分只初始化一次 RNG；内部批次和 super().score 不重置。
            texts = [texts] if isinstance(texts, str) else list(texts)
            if getattr(self, "_scoring", False):
                return implementation(self, texts)
            seed_everything(self.seed)
            self._scoring = True
            try:
                chunks = []
                for start in range(0, len(texts), self.batch_size):
                    batch = texts[start:start + self.batch_size]
                    values = np.asarray(implementation(self, batch), dtype=float)
                    if values.shape != (len(batch),):
                        raise ValueError("score 必须为每条输入返回一个分数")
                    chunks.append(values)
                return np.concatenate(chunks) if chunks else np.empty(0, dtype=float)
            finally:
                self._scoring = False

        cls.score = score

    #: Whether this detector needs access to the source LLM (white-box).
    requires_source_model: bool = False

    def __init__(
        self,
        threshold: float = 0.5,
        device: Optional[str] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        seed: int = DEFAULT_SEED,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        **kwargs,
    ):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size 必须为正整数")
        if not isinstance(max_attempts, int) or max_attempts < 0:
            raise ValueError("max_attempts 必须为非负整数")
        self.threshold = threshold
        self.device = device
        self.batch_size = batch_size
        self.seed = seed
        self.max_attempts = max_attempts
        seed_everything(seed)

    @abstractmethod
    def score(self, texts: Sequence[str]) -> np.ndarray:
        """Return a 1-D array of scores, one per input text."""

    def confidence_from_score(self, score: float) -> float:
        """Map a score to a label confidence in ``[0.5, 1)``.

        Default: ``sigmoid(|score - threshold|)`` — a score exactly on the
        decision boundary gives 0.5 (coin flip); the farther from the
        threshold, the closer to 1.0. Subclasses with probabilistic scores
        may override this, e.g. ``max(p, 1 - p)`` for calibrated scores in
        ``[0, 1]``.
        """
        return float(1.0 / (1.0 + math.exp(-abs(float(score) - self.threshold))))

    def predict(self, texts: Sequence[str]) -> List[DetectionResult]:
        """Threshold the scores into per-text :class:`DetectionResult`."""
        scores = np.asarray(self.score(texts), dtype=float)
        results: List[DetectionResult] = []
        for s in scores:
            s = float(s)
            if not math.isfinite(s):
                results.append(DetectionResult(
                    score=s, label="unknown", confidence=0.0,
                    metadata={"invalid_score": True},
                ))
                continue
            label = "ai" if s > self.threshold else "human"
            results.append(
                DetectionResult(
                    score=s, label=label, confidence=self.confidence_from_score(s)
                )
            )
        return results

    def __call__(self, texts: Sequence[str]) -> List[DetectionResult]:
        return self.predict(texts)
