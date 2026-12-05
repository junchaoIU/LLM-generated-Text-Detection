"""原生组合组件；S5 特征依据 IMGTB MIT 实现，非新检测算法。"""

import json
from pathlib import Path

import numpy as np

from opendetectrl.core.base import BaseDetector
from opendetectrl.core.specs import ComponentSpec


class FeatureEnsemble(BaseDetector):
    def __init__(self, detectors, coefficients, intercept=0.0, **kwargs):
        super().__init__(**kwargs)
        self.detectors = detectors
        self.coefficients = np.asarray(coefficients, dtype=float)
        if self.coefficients.shape != (len(detectors),):
            raise ValueError("集成系数与检测器数量不一致")
        self.intercept, self._scoring = float(intercept), False

    def score(self, texts):
        columns = []
        for detector in self.detectors:
            previous = getattr(detector, "_scoring", False)
            detector._scoring = True
            try:
                columns.append(detector.score(texts))
            finally:
                detector._scoring = previous
        features = np.asarray(columns, dtype=float).T
        return features @ self.coefficients + self.intercept


class S5Detector(BaseDetector):
    """五个原始特征由非 test 集拟合分类器，不将特征向量冒充单一分数。

    特征定义来自 IMGTB methods/utils.py::get_s5，冻结版本见 integrations.catalog。
    版权所有 (c) 2023 Xinlei He，MIT；算法提取保留原始均值／正向 rank 定义。
    """

    def __init__(self, source, coefficients, intercept=0.0, **kwargs):
        super().__init__(**kwargs)
        self.model = source
        self.coefficients = np.asarray(coefficients, dtype=float)
        if self.coefficients.shape != (5,):
            raise ValueError("S5 需要明确的五维非 test 拟合系数")
        self.intercept, self._scoring = float(intercept), False

    def features(self, texts):
        import torch

        output = []
        with torch.inference_mode():
            for text in texts:
                encoded = self.model.tokenizer(
                    text, padding=True, truncation=True, max_length=512, return_tensors="pt"
                ).to(self.model.device)
                labels = encoded.input_ids
                if labels.shape[1] < 2:
                    output.append([float("nan")] * 5)
                    continue
                result = self.model.model(**encoded, labels=labels)
                logits = result.logits[:, :-1]
                entropy = (
                    -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1).mean()
                )
                matches = (
                    logits.argsort(-1, descending=True) == labels[:, 1:].unsqueeze(-1)
                ).nonzero()
                ranks = matches[:, -1].float() + 1
                output.append(
                    [
                        -result.loss.item(),
                        entropy.item(),
                        ranks.mean().item(),
                        torch.log(ranks).mean().item(),
                        torch.square(torch.log(ranks)).mean().item(),
                    ]
                )
        return np.asarray(output)

    def score(self, texts):
        return self.features(texts) @ self.coefficients + self.intercept


class LanguageExperts(BaseDetector):
    """按显式样本语言选专家；缺少专家时拒判，不猜测语言或输出伪零分。"""

    def __init__(self, experts, **kwargs):
        super().__init__(**kwargs)
        self.experts, self._scoring = experts, False

    def score(self, texts):
        raise ValueError("语言专家需要带 language 的样本，请使用 ExperimentRunner")

    def score_records(self, samples):
        output = np.full(len(samples), np.nan)
        for language, detector in self.experts.items():
            indices = [i for i, sample in enumerate(samples) if sample.language == language]
            if not indices:
                continue
            previous = getattr(detector, "_scoring", False)
            detector._scoring = True
            try:
                output[indices] = detector.score([samples[i].text for i in indices])
            finally:
                detector._scoring = previous
        return output


class ImplicitRewardDetector(BaseDetector):
    """IRM 的 log-likelihood ratio，保留 token 总和；官方一致性仍待验证。"""

    def __init__(self, instruct, base, **kwargs):
        super().__init__(**kwargs)
        self.scoring_model, self.sampling_model = instruct, base
        self._scoring = False

    def score(self, texts):
        import torch

        result = []
        with torch.inference_mode():
            for text in texts:
                a, b = self.scoring_model.tokenize(text), self.sampling_model.tokenize(text)
                if not torch.equal(a.input_ids.cpu(), b.input_ids.cpu()):
                    raise ValueError("IRM tokenizer mismatch")
                if a.input_ids.shape[1] < 2:
                    result.append(float("nan"))
                    continue
                labels = a.input_ids[:, 1:]
                la = self.scoring_model.model(**a).logits[:, :-1]
                lb = self.sampling_model.model(**b).logits[:, :-1]
                pa = torch.log_softmax(la, -1).gather(-1, labels.unsqueeze(-1)).sum()
                pb = torch.log_softmax(lb, -1).gather(-1, b.input_ids[:, 1:].unsqueeze(-1)).sum()
                result.append((pa.cpu() - pb.cpu()).item())
        return np.asarray(result)


def load_native(name, kwargs, spec, model_spec=None):
    from opendetectrl.core.model_manager import ModelManager
    from opendetectrl.core.specs import ModelSpec
    from opendetectrl.experiments.runner import ExperimentRunner

    options = dict(kwargs)
    runtime = dict(seed=spec.seed, batch_size=spec.batch_size, max_attempts=spec.max_attempts)
    runner = ExperimentRunner(spec, isolated=False)
    if name == "irm":
        instruct, base = options.get("instruct"), options.get("base")
        if not instruct or not base:
            raise FileNotFoundError("IRM 需要显式配置 instruct 和 base ModelSpec")
        return ImplicitRewardDetector(
            ModelManager().source(ModelSpec(**instruct)),
            ModelManager().source(ModelSpec(**base)),
            **runtime,
        )
    if name == "language_moe":
        if not options.get("experts"):
            raise FileNotFoundError("语言专家需要每种语言的已训练检测器")
        return LanguageExperts(
            {
                lang: runner._load_detector(ComponentSpec(**component))
                for lang, component in options["experts"].items()
            },
            **runtime,
        )
    artifact = options.get("artifact")
    if not artifact:
        raise FileNotFoundError("多特征／S5 检测器需要非 test 拟合的 JSON 分类器产物")
    params = json.loads(Path(artifact).read_text(encoding="utf-8"))
    if params.get("fit_split") == "test" or params.get("schema_version") != 1:
        raise ValueError("非法分类器产物来源")
    if name == "s5":
        if model_spec is None:
            raise FileNotFoundError("S5 需要显式 source ModelSpec")
        return S5Detector(
            ModelManager().source(model_spec),
            params["coefficients"],
            params["intercept"],
            **runtime,
        )
    children = [runner._load_detector(ComponentSpec(**c)) for c in params["detectors"]]
    return FeatureEnsemble(children, params["coefficients"], params["intercept"], **runtime)
