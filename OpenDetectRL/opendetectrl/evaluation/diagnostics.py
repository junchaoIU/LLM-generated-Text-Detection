"""运行时观测、分组覆盖率和失败归类。"""

from collections import Counter
import sys

import numpy as np

from .evaluator import compute_metrics
from opendetectrl.experiments.config import redact_message


def classify_failure(error, stage):
    name = type(error).__name__
    message = redact_message(error)
    lower = message.lower()
    reason = "execution_error"
    if isinstance(error, ImportError):
        reason = "missing_dependency"
    elif "out of memory" in lower:
        reason = "out_of_memory"
    elif "tokenizer" in lower and ("mismatch" in lower or "兼容" in lower):
        reason = "tokenizer_mismatch"
    elif "gated" in lower or "401" in lower or "403" in lower:
        reason = "authorization_required"
    elif isinstance(error, FileNotFoundError) or "local_files_only" in lower:
        reason = "missing_artifact"
    elif isinstance(error, TimeoutError):
        reason = "timeout"
    return {"stage": stage, "reason": reason, "exception": name, "message": message}


def model_runtime(detector):
    result = {}
    for role in (
        "model",
        "scoring_model",
        "sampling_model",
        "observer_model",
        "performer_model",
        "perturber",
    ):
        wrapper = getattr(detector, role, None)
        if wrapper is None:
            continue
        model = (
            getattr(wrapper, "mask_model", None)
            if role == "perturber"
            else getattr(wrapper, "model", wrapper)
        )
        if model is None:
            continue
        config = getattr(model, "config", None)
        params = list(model.parameters()) if hasattr(model, "parameters") else []
        result[role] = {
            "name_or_path": getattr(
                wrapper, "model_name_or_path", getattr(config, "_name_or_path", None)
            ),
            "model_type": getattr(config, "model_type", None),
            "revision": getattr(config, "_commit_hash", None),
            "weight_dtypes": sorted({str(p.dtype) for p in params}),
            "devices": sorted({str(p.device) for p in params}),
            "max_length": getattr(wrapper, "max_length", getattr(detector, "max_length", None)),
        }
    return result


def dimension_report(samples, scores, threshold, dimensions):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(samples),):
        raise ValueError("切片分数必须与样本对齐")
    result = {}
    for dim in dimensions:
        per_value = {}
        for value in sorted({str(getattr(s, dim)) for s in samples}):
            idx = [i for i, s in enumerate(samples) if str(getattr(s, dim)) == value]
            y = [samples[i].label for i in idx]
            s = scores[idx]
            if np.isfinite(s).any():
                per_value[value] = compute_metrics(y, s, threshold)
            else:
                per_value[value] = {
                    "n_input": len(idx),
                    "n_valid": 0,
                    "n_filtered": len(idx),
                    "roc_auc": None,
                }
        result[dim] = per_value
    return result


def invalid_report(samples, rows):
    bad = [row for row in rows if not row["valid"]]
    return {
        "n_input": len(rows),
        "n_valid": len(rows) - len(bad),
        "reasons": dict(Counter(row["invalid_reason"] for row in bad)),
        "label_counts": dict(Counter(str(samples[row["index"]].label) for row in bad)),
    }


class ScoreDiagnostics:
    """仅包装本次加载的实例以观测 tokenizer 和扰动阶段，不修改算法。"""

    def __init__(self, detector):
        self.stage = "score_original"
        self.texts, self.token_counts, self.failed_fills = [], {}, set()
        self.fill_counts = {}
        self.restorations = []
        source = getattr(detector, "model", None) or getattr(detector, "scoring_model", None)
        if source is not None and hasattr(source, "tokenize"):
            original = source.tokenize

            def tokenize(text, *args, **kwargs):
                encoded = original(text, *args, **kwargs)
                ids = getattr(encoded, "input_ids", None)
                if ids is not None:
                    self.token_counts[text] = int(ids.shape[-1])
                return encoded

            self.restorations.append((source, "tokenize", original, "tokenize" in vars(source)))
            source.tokenize = tokenize
        if hasattr(detector, "_get_perturbations"):
            original_perturb = detector._get_perturbations

            def perturb(texts, *args, **kwargs):
                self.stage = "mask_fill"
                groups = original_perturb(texts, *args, **kwargs)
                available = list(range(len(self.texts)))
                for text, group in zip(texts, groups):
                    positions = [i for i in available if self.texts[i] == text]
                    if positions:
                        index = positions[0]
                        available.remove(index)
                        self.fill_counts[index] = {
                            "requested": len(group),
                            "nonempty_texts": sum(bool(v) for v in group),
                        }
                        if not any(group):
                            self.failed_fills.add(index)
                self.stage = "score_perturbations"
                return groups

            self.restorations.append(
                (
                    detector,
                    "_get_perturbations",
                    original_perturb,
                    "_get_perturbations" in vars(detector),
                )
            )
            detector._get_perturbations = perturb

    def close(self):
        for owner, name, original, owned in self.restorations:
            if owned:
                setattr(owner, name, original)
            else:
                delattr(owner, name)
        self.restorations.clear()

    def begin(self, samples):
        self.texts = [s.text for s in samples]
        self.token_counts, self.failed_fills, self.fill_counts = {}, set(), {}
        self.stage = "score_original"

    def invalid_reason(self, index, score):
        if np.isfinite(score):
            return None
        length = self.token_counts.get(self.texts[index])
        if length is not None and length < 2:
            return "short_input"
        if index in self.failed_fills:
            return "mask_fill_failed"
        return (
            "nan_score"
            if np.isnan(score)
            else "positive_inf_score"
            if score > 0
            else "negative_inf_score"
        )


def device_statistics():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return {
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
    return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
