"""攻击文本质量；词面相似度不冒充语义保持保证。"""

import math
from collections import Counter
from difflib import SequenceMatcher

import numpy as np


def text_quality(original, transformed, source_model=None, semantic_encoder=None):
    old, new = original.split(), transformed.split()
    counts = Counter(new)
    result = {
        "character_similarity": SequenceMatcher(None, original, transformed).ratio(),
        "word_edit_ratio": 1 - SequenceMatcher(None, old, new).ratio(),
        "n_words_before": len(old),
        "n_words_after": len(new),
        "distinct_1": len(counts) / len(new) if new else 0.0,
        "distinct_2": len(set(zip(new, new[1:]))) / max(1, len(new) - 1),
        "semantic_similarity": None,
        "perplexity": None,
        "perplexity_before": None,
        "perplexity_delta": None,
    }
    if source_model is not None:
        for key, text in (("perplexity_before", original), ("perplexity", transformed)):
            ll = source_model.get_mean_log_likelihood(text)
            result[key] = math.exp(-ll) if np.isfinite(ll) and -ll < 700 else None
        if result["perplexity_before"] is not None and result["perplexity"] is not None:
            result["perplexity_delta"] = result["perplexity"] - result["perplexity_before"]
    if semantic_encoder is not None:
        vectors = np.asarray(semantic_encoder.encode([original, transformed]), dtype=float)
        if vectors.ndim != 2 or vectors.shape[0] != 2 or not np.isfinite(vectors).all():
            raise ValueError("语义编码必须返回两条有限向量")
        denominator = np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1])
        result["semantic_similarity"] = (
            float(vectors[0] @ vectors[1] / denominator) if denominator else None
        )
    return result


def reference_bleu(reference, transformed):
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    return float(
        sentence_bleu(
            [reference.split()], transformed.split(), smoothing_function=SmoothingFunction().method1
        )
    )
