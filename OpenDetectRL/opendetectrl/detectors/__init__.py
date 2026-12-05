"""Detector implementations.

Importing this package registers all built-in detectors in the global
``DETECTORS`` registry (requires the ``[detectors]`` extras: torch +
transformers).
"""
import warnings

#: Third-party modules whose absence simply means the ``[detectors]`` extras
#: are not installed — in that case we stay silent by design.
_KNOWN_OPTIONAL_DEPS = {"torch", "transformers", "tokenizers", "scipy", "sklearn"}

# Detector default configurations are pure Python (no heavy deps) and are
# exported regardless of whether the [detectors] extras are installed.
from .presets import SKIP_REASONS, default_detector_kwargs  # noqa: F401

try:
    from . import statistical as _statistical  # noqa: F401
    from . import supervised as _supervised  # noqa: F401
    from . import watermark as _watermark  # noqa: F401
    from . import blackbox as _blackbox  # noqa: F401

    DETECTOR_EXTRAS_AVAILABLE = True
except ImportError as e:
    DETECTOR_EXTRAS_AVAILABLE = False
    if e.name not in _KNOWN_OPTIONAL_DEPS:
        # A *genuine* import bug inside a detector module (renamed symbol,
        # missing file, ...) must not be swallowed silently — otherwise all
        # detectors vanish from the registry with no trace.
        warnings.warn(
            f"Failed to import the detectors package: {type(e).__name__}: {e}. "
            "Built-in detectors were NOT registered.",
            ImportWarning,
            stacklevel=2,
        )
