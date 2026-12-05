"""Dataset registry: register and load datasets by name.

Thin wrapper over the shared :class:`opendetectrl.core.registry.Registry`
so that datasets enjoy the same duplicate-registration protection and
error messages as detectors / attackers.
"""
from typing import Dict, List  # noqa: F401  (re-exported typing helpers)

from opendetectrl.core.registry import Registry

_DATASETS = Registry("datasets")


def register_dataset(cls):
    """Decorator to register a dataset class.

    Usage::

        @register_dataset
        class CHEATDataset(BaseDataset):
            name = "cheat"
            ...
    """
    name = getattr(cls, "name", cls.__name__)
    _DATASETS.register(name)(cls)
    return cls


def load_dataset(name: str, **kwargs):
    """Load a dataset by its registered name.

    Args:
        name: Registered dataset name (e.g. ``"cheat"``).
        **kwargs: Passed to the dataset constructor.

    Returns:
        An instance of :class:`BaseDataset`.
    """
    return _DATASETS.get(name)(**kwargs)


def list_datasets() -> List[str]:
    """List all registered dataset names."""
    return _DATASETS.list()


def get_dataset_info(name: str) -> dict:
    """Get metadata about a registered dataset."""
    cls = _DATASETS.get(name)
    return {
        "name": cls.name,
        "domain": cls.domain,
        "source_models": cls.source_models,
        "languages": cls.languages,
    }
