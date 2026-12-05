"""新增攻击能力采用独立适配，不改变已注册攻击器。"""

import random

from opendetectrl.attacks.base import BaseAttacker


class FormatNoiseAttack(BaseAttacker):
    target_dependent = False

    def __init__(self, ratio=0.05, seed=0):
        if not 0 <= ratio <= 1:
            raise ValueError("格式扰动比例必须在 [0,1]")
        self.ratio, self.seed = ratio, seed
        self.records = []

    def attack(self, texts):
        # 使用实验级 RNG，以支持跨 batch 恢复。
        return [
            "".join(
                c + "\u200b" if not c.isspace() and random.random() < self.ratio else c
                for c in text
            )
            for text in texts
        ]


class SpanMaskFillAttack(BaseAttacker):
    target_dependent = False

    def __init__(
        self, model="t5-large", device="cpu", pct_words_masked=0.3, seed=0, max_attempts=10
    ):
        from opendetectrl.detectors.statistical.perturbation import (
            MaskFillPerturber,
            PerturbConfig,
            load_mask_model,
        )
        from opendetectrl.core.model_manager import ModelManager
        from opendetectrl.core.specs import ModelSpec

        self.model = model
        path = ModelManager().check(ModelSpec(model))["path"]
        mask, tokenizer = load_mask_model(path, device)
        config = PerturbConfig(
            mask_filling_model_name=model,
            pct_words_masked=pct_words_masked,
            max_attempts=max_attempts,
        )
        self.perturber = MaskFillPerturber(mask, tokenizer, device, config)
        self.records = []

    def attack(self, texts):
        result = self.perturber.perturb_texts(list(texts))
        if any(not text for text in result):
            raise ValueError("span mask-fill 失败，空输出不能作为成功的攻击变体")
        return result


class HumanizeAttack(BaseAttacker):
    target_dependent = False

    def __init__(
        self, generator, prompt_template="Rewrite naturally while preserving all facts:\n{text}"
    ):
        self.generator, self.template = generator, prompt_template
        self.records = []

    def attack(self, texts):
        return [self.generator.generate(self.template.format(text=text)) for text in texts]
