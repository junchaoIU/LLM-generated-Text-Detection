"""外部检测器 JSONL 适配；只允许已审查的后端类型。"""

import importlib
import json
import os
import random
import subprocess
import sys

import numpy as np

from opendetectrl.core.base import BaseDetector
from opendetectrl.experiments.artifacts import canonical
from opendetectrl.experiments.config import redact_message, reject_secrets


class ExternalDetector(BaseDetector):
    def __init__(
        self,
        backend,
        method,
        kwargs=None,
        python=None,
        timeout=300,
        batch_size=32,
        seed=0,
        max_attempts=10,
        expected_revision=None,
    ):
        self.expected_revision = expected_revision
        super().__init__(batch_size=batch_size, seed=seed, max_attempts=max_attempts)
        if backend not in ("detectzoo", "mgteval", "mgtbench2"):
            raise ValueError("不支持的外部检测后端")
        self.backend, self.method, self.kwargs = backend, method, kwargs or {}
        reject_secrets(self.kwargs)
        self.python, self.timeout = python or sys.executable, timeout
        self.batch_size, self.seed, self.max_attempts = batch_size, seed, max_attempts
        self.threshold, self._scoring = 0.5, False
        self.runtime = {}

    def score(self, texts):
        payload = {
            "schema_version": 1,
            "backend": self.backend,
            "method": self.method,
            "kwargs": self.kwargs,
            "expected_revision": self.expected_revision,
            "texts": list(texts),
            "seed": random.randrange(2**31),
        }
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        process = subprocess.run(
            [self.python, "-m", "opendetectrl.adapters.worker"],
            input=canonical(payload) + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=self.timeout,
            env=env,
        )
        if process.returncode:
            raise FileNotFoundError("外部环境需要配置: " + redact_message(process.stderr))
        try:
            response = json.loads(process.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError) as error:
            raise ValueError("外部 worker 返回的协议不兼容") from error
        if (
            not isinstance(response, dict)
            or type(response.get("schema_version")) is not int
            or response["schema_version"] != 1
        ):
            raise ValueError("外部 worker 协议版本不兼容")
        if "error" in response:
            message = redact_message(response["error"])
            if response.get("reason") == "missing_dependency":
                raise ImportError(message)
            raise RuntimeError(message)
        values = response.get("scores")
        if not isinstance(values, list) or any(
            v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)))
            for v in values
        ):
            raise ValueError("外部 worker 分数必须为数值或 null 的列表")
        runtime = response.get("runtime", {})
        if not isinstance(runtime, dict):
            raise ValueError("外部 worker runtime 必须为对象")
        reject_secrets(runtime)
        if self.expected_revision and (
            runtime.get("git_revision") != self.expected_revision
            or runtime.get("tracked_source_modified") is not False
        ):
            raise ValueError("外部 worker 的实际源码版本未通过核验")
        scores = np.asarray([np.nan if v is None else v for v in values], dtype=float)
        if scores.shape != (len(texts),):
            raise ValueError("外部检测器分数必须与输入对齐")
        self.runtime = runtime
        return scores


def _adadetectgpt_spline_basis(x, start, end, n_bases, order):
    """按作者 helper.py 的节点定义计算恰好 n_bases 列，不改变 beta。

    对照 Mamba413/AdaDetectGPT@ff83b52efd0d2f81afac1692d4ea0765658bb6e0：
    helper.get_knots/get_X_spline_torch；nuisance_func 中先截断下界。
    """
    import torch

    width = end - start
    left, right = start - width * 0.001, end + width * 0.001
    step = (right - left) / (n_bases - order)
    # 作者节点固定使用 float32；计算递推时保留输入精度。
    knots = torch.linspace(
        left - step * order,
        right + step * order,
        n_bases + order + 1,
        dtype=torch.float32,
    ).to(x.device)
    flat = x.clamp_min(start).reshape(-1)
    bases = ((flat[:, None] >= knots[:-1]) & (flat[:, None] < knots[1:])).to(x.dtype)
    bases[:, -1] += (flat == knots[-1]).to(x.dtype)
    for degree in range(1, order + 1):
        count = len(knots) - degree - 1
        first = (flat[:, None] - knots[:count]) / (knots[degree : degree + count] - knots[:count])
        second = (knots[degree + 1 : degree + count + 1] - flat[:, None]) / (
            knots[degree + 1 : degree + count + 1] - knots[1 : count + 1]
        )
        bases = first * bases[:, :count] + second * bases[:, 1 : count + 1]
    return bases.reshape(*x.shape, n_bases)


def _repair_adadetectgpt(detector, runtime):
    """仅为已核验的冻结 DetectZoo 实例绑定兼容函数，不修改外部模块或磁盘。"""
    import inspect
    from types import FunctionType, MethodType
    import torch
    from opendetectrl.integrations.catalog import SOURCES, backend_runtime

    module = importlib.import_module("detectzoo.detectors.text.ada_detect_gpt")
    source = backend_runtime("detectzoo", module.__file__)
    if (
        runtime.get("catalog_revision_verified") is not True
        or source["catalog_revision_verified"] is not True
        or type(detector) is not module.AdaDetectGPTDetector
    ):
        raise ValueError(
            "AdaDetectGPT 样条兼容修复只支持已核验的冻结 DetectZoo 源码；可显式选择 upstream"
        )
    n, order = detector.n_bases, detector.spline_order
    start, end = detector.spline_start, detector.spline_end
    if type(n) is not int or type(order) is not int or not 0 <= order < n:
        raise ValueError("AdaDetectGPT 样条要求整数 n_bases > spline_order >= 0")
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, (int, float))
        or not isinstance(end, (int, float))
        or not np.isfinite([start, end]).all()
        or not start < end
    ):
        raise ValueError("AdaDetectGPT 样条区间必须有限且 start < end")
    beta = np.asarray(detector.beta_list, dtype=float)
    if beta.shape != (n + 1,) or not np.isfinite(beta).all():
        raise ValueError(
            "AdaDetectGPT beta 必须含 n_bases + 1 个有限系数（含截距），不自动补齐或截断"
        )
    # 克隆函数的 globals，仅替换当前实例调用链中的 basis；原始 predict 可用于复现。
    witness_globals = dict(
        module._apply_witness.__globals__, _bspline_basis=_adadetectgpt_spline_basis
    )
    witness = FunctionType(module._apply_witness.__code__, witness_globals)
    original = inspect.unwrap(module.AdaDetectGPTDetector.predict)
    predict = FunctionType(
        original.__code__,
        dict(original.__globals__, _apply_witness=witness),
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    predict.__kwdefaults__ = original.__kwdefaults__
    detector.predict = MethodType(torch.no_grad()(predict), detector)
    return {
        "name": "adadetectgpt_author_bspline_v1",
        "backend_revision": SOURCES["detectzoo"]["revision"],
        "source_module_path": source["module_path"],
        "source_module_sha256": source["module_sha256"],
        "reference_repository": "https://github.com/Mamba413/AdaDetectGPT",
        "reference_revision": "ff83b52efd0d2f81afac1692d4ea0765658bb6e0",
        "scope": "节点、基数与下界截断；其余 DetectZoo 评分公式及 beta 保持不变",
        "upstream_unmodified": True,
        "official_equivalence_verified": False,
    }


def execute(payload):
    if payload.get("schema_version") != 1:
        raise ValueError("worker 协议版本不兼容")
    kwargs = dict(payload.get("kwargs", {}))
    reject_secrets(kwargs)
    backend, method = payload["backend"], payload["method"]

    def verify(module):
        from opendetectrl.integrations.catalog import backend_runtime

        if getattr(module, "__file__", None):
            return backend_runtime(backend, module.__file__, payload.get("expected_revision"))
        if payload.get("expected_revision"):
            raise ValueError("后端模块没有可核验的源码路径")
        return {"backend": "injected", "official_equivalence_verified": False}

    if backend == "detectzoo":
        module = importlib.import_module("detectzoo")
        runtime = verify(module)
        spline_mode = (
            kwargs.pop("adadetectgpt_spline", "author") if method == "adadetectgpt" else None
        )
        if method == "adadetectgpt" and spline_mode not in ("author", "upstream"):
            raise ValueError("adadetectgpt_spline 只支持 author 或 upstream")
        detector = module.load_detector(method, **kwargs)
        if spline_mode == "author":
            runtime["compatibility_patch"] = _repair_adadetectgpt(detector, runtime)
        score = lambda texts: [detector.predict(text).score for text in texts]
    elif backend == "mgteval":
        try:
            module = importlib.import_module("mgt_eval.detectors")
        except ImportError:
            module = importlib.import_module("detectors")
        runtime = verify(module)
        # 公共阈值／概率校准由本框架完成，默认不触发上游自动校准产物。
        kwargs.setdefault("auto_calibrate", False)
        detector = module.get_detector_cls(method)(**kwargs)
        if hasattr(detector, "load") and not getattr(detector, "is_loaded", False):
            detector.load()
        score = detector.score_batch
    elif backend == "mgtbench2":
        module = importlib.import_module("mgtbench")
        runtime = verify(module)
        detector = module.AutoDetector.from_detector_name(method, **kwargs)
        score = lambda texts: detector.detect(texts)
    else:
        raise ValueError("未知 worker 后端")
    random.seed(payload["seed"])
    np.random.seed(payload["seed"])
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(payload["seed"])
    scores = np.asarray(score(payload["texts"]), dtype=float)
    if scores.shape != (len(payload["texts"]),):
        raise ValueError("外部算法返回了非标量分数，不能静默转换为代理分数")
    return {
        "schema_version": 1,
        "scores": scores.tolist(),
        "runtime": dict(runtime, method=method),
    }


def main():
    import contextlib

    try:
        payload = json.load(sys.stdin)
        # 第三方初始化日志可能包含原文；不直接转发。
        with (
            open(os.devnull, "w") as null,
            contextlib.redirect_stdout(null),
            contextlib.redirect_stderr(null),
        ):
            result = execute(payload)
    except Exception as error:
        result = {
            "schema_version": 1,
            "error": redact_message(error),
            "reason": "missing_dependency" if isinstance(error, ImportError) else "execution_error",
        }
    print(canonical(result))


if __name__ == "__main__":
    main()
