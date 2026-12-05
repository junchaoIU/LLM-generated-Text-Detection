# Import config first — sets HF cache dirs before any model loading.
from opendetectrl.core.config import (  # noqa: F401
    CACHE_ROOT,
    DATASET_CACHE_ROOT,
    DEFAULT_AUX_MODELS,
    DEFAULT_OBSERVER_MODEL,
    DEFAULT_PROXY_MODEL,
    MODEL_CACHE_DIR,
    resolve_model_path,
)

from opendetectrl.core import (
    BaseDetector,
    DetectionResult,
    SourceModel,
    list_attackers,
    list_detectors,
    load_attack,
    load_detector,
    register_attacker,
    register_detector,
)
from opendetectrl.attacks.base import BaseAttacker
from opendetectrl.datasets import (
    BALANCE_DIMS,
    BaseDataset,
    CHEATDataset,
    DetectRLXDataset,
    DatasetSample,
    cross_dim_splits,
    filter_samples,
    get_unique_values,
    list_datasets,
    load_dataset,
    sample_balanced,
    to_binary_labels,
    to_ternary_labels,
)
from opendetectrl.evaluation.evaluator import (
    Evaluator,
    calibrate_threshold,
    compute_metrics,
    split_texts_labels,
)
from opendetectrl.evaluation.robustness import (
    RobustnessMatrix,
    evaluate_robustness,
)

import warnings

# Import detectors package to register all built-in detectors.
# Missing *known* optional dependencies (torch/transformers/...) only
# disable the extras; anything else must not be silently swallowed.
_DETECTOR_OPTIONAL_DEPS = {"torch", "transformers", "tokenizers", "scipy", "sklearn"}

try:
    from opendetectrl import detectors as _detectors  # noqa: F401
except ImportError as e:
    if getattr(e, "name", None) not in _DETECTOR_OPTIONAL_DEPS:
        warnings.warn(
            f"Failed to import the detectors package: {type(e).__name__}: {e}. "
            "Built-in detectors were NOT registered.",
            ImportWarning,
            stacklevel=2,
        )

__version__ = "0.0.1"

__all__ = [
    "BaseDetector",
    "DetectionResult",
    "SourceModel",
    "BaseAttacker",
    "BaseDataset",
    "DatasetSample",
    "CHEATDataset",
    "DetectRLXDataset",
    "cross_dim_splits",
    "filter_samples",
    "get_unique_values",
    "sample_balanced",
    "BALANCE_DIMS",
    "to_binary_labels",
    "to_ternary_labels",
    "Evaluator",
    "calibrate_threshold",
    "compute_metrics",
    "split_texts_labels",
    "evaluate_robustness",
    "RobustnessMatrix",
    "register_detector",
    "register_attacker",
    "load_detector",
    "load_attack",
    "list_detectors",
    "list_attackers",
    "load_dataset",
    "list_datasets",
    "__version__",
]
