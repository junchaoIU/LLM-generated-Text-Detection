"""MarkLLM Apache-2.0 可选适配，水印任务与普通检测基准分离。"""

import random
import sys

import numpy as np

from opendetectrl.evaluation.quality import text_quality, reference_bleu
from opendetectrl.experiments.artifacts import capture_rng, restore_rng, fingerprint, json_safe

ALGORITHMS = frozenset(
    {
        "KGW",
        "Unigram",
        "SWEET",
        "UPV",
        "SIR",
        "XSIR",
        "Unbiased",
        "DIP",
        "EWD",
        "EXP",
        "EXPGumbel",
        "EXPEdit",
        "ITSEdit",
        "SynthID",
        "TS",
        "PF",
        "MorphMark",
        "Adaptive",
        "KSEMSTAMP",
        "SEMSTAMP",
        "IE",
        "TextSeal",
        "TextSeal2",
        "E2E",
        "DEW",
    }
)


class MarkLLMAdapter:
    def __init__(
        self,
        algorithm="KGW",
        algorithm_config=None,
        model=None,
        generation_parameters=None,
        watermarker=None,
        worker_python=None,
        quality_parameters=None,
        seed=0,
        expected_revision=None,
    ):
        if algorithm not in ALGORITHMS:
            raise ValueError("未审查的水印算法")
        self.algorithm = algorithm
        self.worker_python = worker_python
        self.seed = seed
        self.quality_parameters = dict(quality_parameters or {})
        if set(self.quality_parameters) - {"perplexity", "bleu"} or any(
            type(v) is not bool for v in self.quality_parameters.values()
        ):
            raise ValueError("quality_parameters 仅支持显式 perplexity/bleu 布尔开关")
        self.source = None
        self.runtime = {"backend": "injected", "official_equivalence_verified": False}
        self.remote_options = dict(
            algorithm=algorithm,
            algorithm_config=algorithm_config,
            model=model,
            generation_parameters=generation_parameters,
            quality_parameters=quality_parameters,
            seed=seed,
            expected_revision=expected_revision,
        )
        if worker_python:
            return
        if watermarker is not None:
            self.watermarker = watermarker
            return
        if not model or not algorithm_config:
            raise FileNotFoundError("水印任务需要显式 ModelSpec 和本地算法配置路径")
        from pathlib import Path

        if not Path(algorithm_config).is_file():
            raise FileNotFoundError("水印算法配置不存在")
        import watermark.auto_watermark as backend_module
        from watermark.auto_watermark import AutoWatermark
        from utils.transformers_config import TransformersConfig
        from opendetectrl.core.model_manager import ModelManager
        from opendetectrl.core.specs import ModelSpec

        from opendetectrl.integrations.catalog import backend_runtime

        self.runtime = backend_runtime("markllm", backend_module.__file__, expected_revision)
        source = self.source = ModelManager().source(ModelSpec(**model))
        config = TransformersConfig(
            model=source.model,
            tokenizer=source.tokenizer,
            vocab_size=len(source.tokenizer),
            device=str(source.device),
            **(generation_parameters or {"max_new_tokens": 128}),
        )
        try:
            if algorithm == "ITSEdit":
                # 冻结上游的该类仍采用路径＋TransformersConfig 构造接口。
                from watermark.its_edit import ITSEdit

                self.watermarker = ITSEdit(algorithm_config, config)
                self.runtime["loader"] = "ITSEdit(path, transformers_config)"
            else:
                self.watermarker = AutoWatermark.load(algorithm, algorithm_config, config)
                self.runtime["loader"] = "AutoWatermark.load"
        except BaseException:
            self.close()
            raise

    def quality(self, original, transformed):
        if self.quality_parameters.get("perplexity") and self.source is None:
            raise ValueError("PPL 评估需要实际加载的生成模型")
        result = text_quality(
            original,
            transformed,
            source_model=self.source if self.quality_parameters.get("perplexity") else None,
        )
        result["reference_bleu"] = (
            reference_bleu(original, transformed) if self.quality_parameters.get("bleu") else None
        )
        result["semantic_guarantee"] = False
        return result

    def visualization(self, text):
        data = self.watermarker.get_data_for_visualization(text)
        if data is None:
            return None
        result = json_safe(
            {
                key: getattr(data, key)
                for key in ("decoded_tokens", "highlight_values", "weights")
                if hasattr(data, key) and getattr(data, key) is not None
            }
        )
        tokens = result.get("decoded_tokens", [])
        if any(
            len(result[key]) != len(tokens)
            for key in ("highlight_values", "weights")
            if key in result
        ):
            raise ValueError("水印 token 可视化数据未对齐")
        return result

    def close(self):
        if self.source is not None:
            from opendetectrl.core.model_manager import ModelManager

            self.watermarker = None
            ModelManager.unload(self.source)
            self.source = None

    def run(self, prompts, attacker=None, save_text=False, attacker_spec=None, experiment=None):
        if self.worker_python:
            if attacker is not None:
                raise ValueError("外部水印攻击请传 attacker_spec，不传进程内对象")
            from .tool_worker import invoke_tool

            return invoke_tool(
                "markllm",
                {
                    "options": self.remote_options,
                    "prompts": list(prompts),
                    "save_text": save_text,
                    "attacker": attacker_spec,
                    "experiment": experiment,
                },
                self.worker_python,
            )["rows"]
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.manual_seed(self.seed)
        rows = []
        for index, prompt in enumerate(prompts):
            before = capture_rng()
            marked = self.watermarker.generate_watermarked_text(prompt)
            after = capture_rng()
            restore_rng(before)
            try:
                unmarked = self.watermarker.generate_unwatermarked_text(prompt)
            finally:
                restore_rng(after)
            if any(not isinstance(text, str) or not text for text in (marked, unmarked)):
                raise ValueError("水印生成输出必须为非空字符串")
            attackers = (
                attacker
                if isinstance(attacker, dict)
                else ({"attack": attacker} if attacker is not None else {})
            )
            variants = {name: attack.attack([marked])[0] for name, attack in attackers.items()}
            if any(not isinstance(text, str) or not text for text in variants.values()):
                raise ValueError("水印攻击产生了非法变体")
            transformed = next(iter(variants.values()), marked)
            row = {
                "index": index,
                "algorithm": self.algorithm,
                "prompt_sha256": fingerprint(prompt),
                "watermarked_detection": self.watermarker.detect_watermark(marked),
                "unwatermarked_detection": self.watermarker.detect_watermark(unmarked),
                "attacked_detection": self.watermarker.detect_watermark(transformed),
                "quality": self.quality(marked, transformed),
                "paired_quality": self.quality(unmarked, marked),
                "paired_generation": "same_prompt_same_initial_rng",
                "runtime": self.runtime,
                "validation_status": "unverified",
                "attacks": {
                    name: {
                        "detection": self.watermarker.detect_watermark(text),
                        "quality": self.quality(marked, text),
                    }
                    for name, text in variants.items()
                },
            }
            if save_text:
                for name, text in variants.items():
                    row["attacks"][name]["text"] = text
                row.update(
                    prompt=prompt,
                    watermarked_text=marked,
                    unwatermarked_text=unmarked,
                    attacked_text=transformed,
                )
                row["visualization_status"] = "not_available_in_backend"
                if hasattr(self.watermarker, "get_data_for_visualization"):
                    for key, text in (
                        ("visualization", marked),
                        ("unwatermarked_visualization", unmarked),
                    ):
                        data = self.visualization(text)
                        if data is not None:
                            row[key] = data
                    if "visualization" in row:
                        row["visualization_status"] = "available"
                    for name, text in variants.items():
                        data = self.visualization(text)
                        if data is not None:
                            row["attacks"][name]["visualization"] = data
            rows.append(row)
        return rows
