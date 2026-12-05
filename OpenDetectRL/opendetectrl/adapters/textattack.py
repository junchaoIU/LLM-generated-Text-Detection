"""TextAttack MIT 可选适配：目标检测器、约束、预算与搜索保持显式。"""

import contextlib
import os
import sys
from pathlib import Path

import numpy as np

from opendetectrl.attacks.base import BaseAttacker


def _wrapper_class():
    """延迟构造可由 spawn/pickle 在模块名下重新解析的模型适配类。"""
    from textattack.models.wrappers import ModelWrapper

    cached = globals().get("SearchModelWrapper")
    if cached is not None and cached.__bases__[0] is ModelWrapper:
        return cached

    class SearchModelWrapper(ModelWrapper):
        def __init__(self, detector, threshold):
            self.detector, self.threshold = detector, threshold
            self.model = detector

        def __call__(self, values):
            scores = np.asarray(self.detector.score(values), dtype=float)
            if scores.shape != (len(values),) or not np.isfinite(scores).all():
                raise ValueError("目标检测器不可打分，不能视为攻击成功")
            # 仅用于单调的搜索目标，不是校准后的概率。
            ai = np.exp(-np.logaddexp(0, -(scores - self.threshold)))
            return np.column_stack([1 - ai, ai])

    SearchModelWrapper.__qualname__ = "SearchModelWrapper"
    globals()["SearchModelWrapper"] = SearchModelWrapper
    return SearchModelWrapper


def __getattr__(name):
    if name == "SearchModelWrapper":
        return _wrapper_class()
    raise AttributeError(name)


class TextAttackAdapter(BaseAttacker):
    target_dependent = True

    def __init__(
        self,
        detector=None,
        threshold=0.5,
        recipe="TextFoolerJin2019",
        query_budget=100,
        max_percent=0.2,
        seed=0,
        parallel=False,
        checkpoint_interval=None,
        checkpoint_dir="checkpoints",
        worker_python=None,
        target_config=None,
        experiment_config=None,
        expected_revision=None,
    ):
        self.expected_revision = expected_revision
        if type(query_budget) is not int or query_budget < 1 or not 0 < max_percent <= 1:
            raise ValueError("查询预算和修改比例无效")
        self.detector, self.threshold = detector, threshold
        self.recipe, self.query_budget, self.max_percent = recipe, query_budget, max_percent
        self.seed, self.parallel = seed, parallel
        self.checkpoint_interval, self.checkpoint_dir = checkpoint_interval, checkpoint_dir
        self.records = []
        self.worker_python, self.target_config, self.experiment_config = (
            worker_python,
            target_config,
            experiment_config,
        )

    def attack(self, texts):
        if self.worker_python:
            if not self.target_config or not self.experiment_config:
                raise ValueError("外部 TextAttack 需要序列化的目标检测器和实验配置")
            from .tool_worker import invoke_tool

            result = invoke_tool(
                "textattack",
                {
                    "target": self.target_config,
                    "experiment": self.experiment_config,
                    "texts": list(texts),
                    "options": {
                        "threshold": self.threshold,
                        "recipe": self.recipe,
                        "query_budget": self.query_budget,
                        "max_percent": self.max_percent,
                        "seed": self.seed,
                        "parallel": self.parallel,
                        "checkpoint_interval": self.checkpoint_interval,
                        "checkpoint_dir": self.checkpoint_dir,
                        "expected_revision": self.expected_revision,
                    },
                },
                self.worker_python,
            )
            self.records = result["records"]
            return result["texts"]
        if self.detector is None:
            raise ValueError("缺少目标检测器")
        if "textattack" not in sys.modules:
            cache = Path(os.environ.get("TA_CACHE_DIR", str(Path.home() / ".cache" / "textattack")))
            if not (cache / "post_install_check_3").is_file():
                raise FileNotFoundError(
                    "TextAttack 首次导入会自动下载资源；请先在独立环境显式准备或禁用 post-install 下载"
                )
        try:
            import textattack
        except LookupError as error:
            raise FileNotFoundError(
                "TextAttack 缺少本地 NLTK 语料；请在独立环境显式准备 stopwords 等所需资源"
            ) from error
        from opendetectrl.integrations.catalog import backend_runtime

        runtime = (
            backend_runtime("textattack", textattack.__file__, self.expected_revision)
            if getattr(textattack, "__file__", None)
            else {"backend": "injected", "official_equivalence_verified": False}
        )
        from textattack import AttackArgs, Attacker
        from textattack.attack_recipes import (
            TextFoolerJin2019,
            TextBuggerLi2018,
            DeepWordBugGao2018,
            BAEGarg2019,
        )
        from textattack.constraints.overlap import MaxWordsPerturbed
        from textattack.datasets import Dataset

        recipes = {
            c.__name__: c
            for c in (TextFoolerJin2019, TextBuggerLi2018, DeepWordBugGao2018, BAEGarg2019)
        }
        if self.recipe not in recipes:
            raise ValueError("未审查的 TextAttack recipe")
        try:
            attack = recipes[self.recipe].build(_wrapper_class()(self.detector, self.threshold))
        except LookupError as error:
            raise FileNotFoundError("TextAttack recipe 缺少显式准备的本地语料或资源") from error
        attack.constraints.append(MaxWordsPerturbed(max_percent=self.max_percent))
        attack.goal_function.query_budget = self.query_budget
        args = AttackArgs(
            num_examples=len(texts),
            query_budget=self.query_budget,
            random_seed=self.seed,
            parallel=self.parallel,
            checkpoint_interval=self.checkpoint_interval,
            checkpoint_dir=self.checkpoint_dir,
            disable_stdout=True,
        )
        with (
            open(os.devnull, "w") as null,
            contextlib.redirect_stdout(null),
            contextlib.redirect_stderr(null),
        ):
            results = list(
                Attacker(attack, Dataset([(text, 1) for text in texts]), args).attack_dataset()
            )
        if len(results) != len(texts):
            raise ValueError("TextAttack 输出未与输入对齐")
        self.records = [
            {
                "query_count": int(result.num_queries),
                "stop_reason": type(result).__name__,
                "target_dependent": True,
                "recipe": self.recipe,
                "query_budget": self.query_budget,
                "runtime": runtime,
            }
            for result in results
        ]
        return [result.perturbed_result.attacked_text.text for result in results]
