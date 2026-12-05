"""Declarative default configurations for built-in detectors.

Detectors differ in which checkpoints / proxy models they expect as
constructor arguments. Centralizing those defaults here keeps examples
lean (see ``examples/evaluate_detectrl_x.py``) and gives users one place
to look up how a detector is wired by default.

Terminology:

- **proxy model**: the causal LM that zero-shot and perturbation-based
  detectors use to score text (default ``Qwen/Qwen3-4B``); examples pass
  the local snapshot path of a cached model.
- **multi-model detectors** (Sniffer / Ghostbuster / LLMDet / Binoculars)
  complement the proxy with other Qwen3 family members, which share the
  same tokenizer.
- **black-box detectors**: prompt an LLM to judge text; in local
  setups they reuse the same proxy model.
- **supervised detectors**: ship with default HF classifiers and need
  no extra arguments.

Usage::

    from opendetectrl.detectors.presets import SKIP_REASONS, default_detector_kwargs

    kwargs = default_detector_kwargs("fast_detect_gpt", proxy_model=snapshot)
    detector = load_detector("fast_detect_gpt", **kwargs) if kwargs else None
"""
from opendetectrl.core.config import (
    DEFAULT_AUX_MODELS,
    DEFAULT_OBSERVER_MODEL,
    DEFAULT_PROXY_MODEL,
    MODEL_CACHE_DIR,
)

#: Detectors that need extra preparation (calibration scores, fitting,
#: private checkpoints, ...) and one-line reasons for skipping them.
SKIP_REASONS = {
    "ada_detect_gpt": "needs calibration scores",
    "poger": "needs fitting on training data",
    "ood_detection": "needs reference texts / fitting",
    "gpt_paternity_test": "needs fitting on training data",
    "repreguard": "needs fitting on training data (RepReader)",
    "drgd": "needs trained checkpoint (model_path)",
    "synthid_text": "needs gemma-2b checkpoint",
    "private_watermark": "needs watermark checkpoint",
    "cater": "needs trigger phrase setup",
    "drw": "needs trigger set",
}

#: Zero-shot / statistical detectors that take a single ``model_name``.
_QWEN_SOURCE = {
    "log_likelihood", "rank", "log_rank", "entropy",
    "lrr", "dna_gpt", "gecscore",
    "gpt_who", "gltr",
    "polish_ratio", "text_fluoroscopy",
    "seqxgpt", "biscope",
}

# 正式评估使用官方 T5 掩码填充；随机填充仅作为显式调试选项。
_PERTURB_T5 = {"detect_gpt", "npr"}

#: Watermark detectors that only need a tokenizer vocabulary.
_TOKENIZER_ONLY_WATERMARKS = {"kgw_watermark", "unigram_watermark"}

#: Black-box detectors driven by an LLM (local HF path; no API needed).
_BLACKBOX_LM = {
    "chatgpt_as_detector", "beat_llms", "checkgpt",
    "outfox", "raidar", "ship_of_theseus",
}

#: Supervised detectors: default HF checkpoints, no extra arguments.
_SUPERVISED = {
    "roberta_openai", "roberta_large_openai", "hf_classifier",
    "deberta_classifier", "radar", "radar_mix", "grover",
    "detective", "remodetect", "damage", "notai", "mpu",
    "tweepfake", "deepfake_wild", "coco", "conda",
}


def default_detector_kwargs(name: str, proxy_model: str = None, cache_dir: str = None):
    """Return constructor kwargs for ``name``, or ``None`` to skip it.

    Args:
        name: Registered detector name.
        proxy_model: Model name / local snapshot path of the proxy LM
            used by zero-shot, perturbation and black-box detectors
            (default :data:`DEFAULT_PROXY_MODEL`).
        cache_dir: HF cache directory (only used by ``llmdet``).

    Returns:
        dict of constructor kwargs, ``{}`` for detectors without
        required arguments, or ``None`` for detectors listed in
        :data:`SKIP_REASONS`.
    """
    if proxy_model is None:
        proxy_model = DEFAULT_PROXY_MODEL
    if cache_dir is None:
        cache_dir = MODEL_CACHE_DIR

    if name in _QWEN_SOURCE:
        return {"model_name": proxy_model}

    if name == "stylometric":
        return {}  # no LM needed

    if name in _PERTURB_T5:
        return {"model_name": proxy_model, "cache_dir": cache_dir}

    if name == "fast_detect_gpt":
        return {"scoring_model_name": proxy_model, "sampling_model_name": proxy_model}

    if name == "llmdet":
        # ``model_name`` would take priority over the reference list, so
        # only the multi-model list is passed.
        return {
            "reference_model_names": [proxy_model, *DEFAULT_AUX_MODELS],
            "cache_dir": cache_dir,
        }

    if name == "sniffer":
        return {"model_names": [proxy_model, DEFAULT_AUX_MODELS[0]]}

    if name == "binoculars":
        # Official pairing is base (observer) + instruct (performer) of one
        # family (falcon-7b / falcon-7b-instruct); here Qwen3-4B-Base + proxy.
        return {
            "observer_name_or_path": DEFAULT_OBSERVER_MODEL,
            "performer_name_or_path": proxy_model,
        }

    if name == "ghostbuster":
        return {"model_names": [proxy_model, *DEFAULT_AUX_MODELS]}

    if name in _TOKENIZER_ONLY_WATERMARKS:
        return {"model_name": proxy_model}

    # Remaining watermark detectors need keys / dedicated checkpoints.
    if name in SKIP_REASONS:
        return None

    if name in _BLACKBOX_LM:
        return {"model_name": proxy_model}

    if name in _SUPERVISED:
        return {}

    return {"model_name": proxy_model}