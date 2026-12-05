"""冻结的来源与覆盖清单；接入状态与真实模型验证状态分离。"""

import ast
import inspect
import re
from pathlib import Path


SOURCES = {
    "textattack": {
        "repository": "https://github.com/QData/TextAttack",
        "revision": "f800c2c03baba5c380d7bac69ed6060f131c8bd3",
        "license": "MIT",
        "license_text_verified": True,
    },
    "markllm": {
        "repository": "https://github.com/THU-BPM/MarkLLM",
        "revision": "8ba5d096474e075a4940462e6ff20dd6b21aa2e6",
        "license": "Apache-2.0",
        "license_text_verified": True,
    },
    "mgtbench2": {
        "repository": "https://github.com/Y-L-LIU/MGTBench-2.0",
        "revision": "792971090d3bd12012d1fdbcf6679ff2c70acb22",
        "license": "MIT",
        "license_text_verified": True,
    },
    "imgtb": {
        "repository": "https://github.com/kinit-sk/IMGTB",
        "revision": "e2cf6b3427c571384ec6782b394dc01398543e4b",
        "license": "MIT",
        "license_text_verified": True,
    },
    "detectzoo": {
        "repository": "https://github.com/sadjadeb/DetectZoo",
        "revision": "4066aefa74c20b89dbff45e21b89d691bf7a4216",
        "license": "Apache-2.0",
        "license_text_verified": False,
    },
    "mgteval": {
        "repository": "https://github.com/Liyuuuu111/MGT-Eval",
        "revision": "25d3a6b8e5fbca79b46f800879fecf473b2f3303",
        "license": "declared Apache-2.0; confirmation pending",
        "license_text_verified": False,
    },
    "raid": {
        "repository": "https://github.com/liamdugan/raid",
        "revision": "84c2ea413752a39def012394a0ce905c8a692b05",
        "license": "audit_pending",
        "license_text_verified": False,
    },
    "detectrl": {
        "repository": "https://github.com/NLP2CT/DetectRL",
        "revision": "3472f0ae3cc81133c821e901f6d5c8f79c60dd23",
        "license": "audit_pending",
        "license_text_verified": False,
    },
}

# 仅通过用户安装的外部环境调用，不复制未确认许可的源代码或权重。
EXTERNAL_METHODS = {
    "lastde": ("detectzoo", "lastde"),
    "lastde_pp": ("detectzoo", "lastde_pp"),
    "tocsin": ("detectzoo", "tocsin"),
    "glimpse": ("detectzoo", "glimpse"),
    "ipad": ("detectzoo", "ipad"),
    "dna_detectllm": ("detectzoo", "dna_detectllm"),
    "phd": ("detectzoo", "phd"),
    "mle_ide": ("detectzoo", "mle_ide"),
    "dsvdd": ("detectzoo", "dsvdd"),
    "hrn": ("detectzoo", "hrn"),
    "energy_detector": ("detectzoo", "energy_detector"),
    "imbd": ("detectzoo", "imbd"),
    "irm": ("detectzoo", "irm"),
    "greater": ("mgteval", "greater"),
    "pecola": ("mgteval", "pecola"),
    "demasq": ("mgtbench2", "demasq"),
    "s5": ("imgtb", "S5"),
    "language_moe": ("imgtb", "PerLanguageMixtureOfExperts"),
}

BACKEND_METHODS = {
    "detectzoo": (
        "log_likelihood",
        "log_rank",
        "rank",
        "entropy",
        "lrr",
        "lastde",
        "gecscore",
        "irm",
        "biscope",
        "tocsin",
        "ipad",
        "detectgpt",
        "fast_detectgpt",
        "adadetectgpt",
        "npr",
        "lastde_pp",
        "glimpse",
        "binoculars",
        "dna_gpt",
        "dna_detectllm",
        "revise_detect",
        "raidar",
        "ghostbuster",
        "text_fluoroscopy",
        "coco",
        "phd",
        "mle_ide",
        "roberta_base",
        "roberta_large",
        "chatgpt_detector",
        "radar",
        "imbd",
        "remodetect",
        "detective",
        "dsvdd",
        "hrn",
        "energy_detector",
    ),
    "mgteval": (
        "binoculars",
        "detectgpt",
        "fastdetectgpt",
        "gltr",
        "likelihood",
        "rank",
        "logrank",
        "entropy",
        "lrr",
        "npr",
        "raidar",
        "tocsin",
        "dnadetectllm",
        "dnagpt",
        "lastde",
        "lastdepp",
        "pretrained",
        "openai-detector-base",
        "openai-detector-large",
        "simpleai-detector",
        "radar",
        "greater",
        "detective",
        "coco",
        "imbd",
        "longformer",
        "longerformer",
        "mpu",
        "pecola",
        "taste",
    ),
    "mgtbench2": (
        "gptzero",
        "ll",
        "rank",
        "rank_GLTR",
        "entropy",
        "detectGPT",
        "fast-detectGPT",
        "Binoculars",
        "DNA-GPT",
        "NPR",
        "LRR",
        "GPTZero",
        "RADAR",
        "OpenAI-D",
        "ConDA",
        "ChatGPT-D",
        "LM-D",
        "demasq",
        "incremental",
        "baseline",
        "generate",
        "rn",
    ),
}

FEATURES = {
    "strict_configuration": "experiments.config",
    "task_runner": "experiments.runner",
    "transactional_resume": "experiments.artifacts",
    "data_readers": "datasets.readers",
    "dataset_building": "datasets.builder",
    "source_audit": "datasets.provenance",
    "model_management": "core.model_manager",
    "probability_calibration": "evaluation.calibration",
    "statistical_analysis": "evaluation.statistics",
    "failure_diagnostics": "evaluation.diagnostics",
    "quality_metrics": "evaluation.quality",
    "textattack": "adapters.textattack",
    "watermark_pipeline": "adapters.markllm",
    "training": "training.trainer",
    "fewshot_incremental_attribution": "training.tasks",
    "offline_report": "reporting.html",
    "plots": "reporting.plots",
    "cli": "cli",
    "web_ui": "server.app",
}


def native_inventory():
    from opendetectrl.core.registry import DETECTORS, list_detectors
    from opendetectrl.detectors.presets import SKIP_REASONS
    from opendetectrl.experiments.artifacts import fingerprint

    rows = []
    for name in list_detectors():
        cls = DETECTORS.get(name)
        module = inspect.getmodule(cls)
        path = Path(inspect.getfile(cls))
        text = path.read_text(encoding="utf-8")
        header = ast.get_docstring(ast.parse(text)) or ""
        urls = sorted(
            set(re.findall(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", header))
        )
        rows.append(
            {
                "name": name,
                "module": module.__name__,
                "class": cls.__name__,
                "source_path": str(path),
                "source_sha256": fingerprint(text),
                "reference_urls": urls or None,
                "citation_claim": header.splitlines()[0] if header else None,
                "requires_source_model": bool(getattr(cls, "requires_source_model", False)),
                "setup_reason": SKIP_REASONS.get(name),
                "reference_review": "unverified",
            }
        )
    return rows


def method_catalog():
    result = {
        row["name"]: {
            "implementation": "native",
            "verification": "unverified",
            "requires": row["setup_reason"] or "检查模型配置与检查点",
            "provenance": row,
        }
        for row in native_inventory()
    }
    for name, (backend, method) in EXTERNAL_METHODS.items():
        # 同名并不等于同论文；禁止覆盖已有实现的身份。
        key = name if name not in result else backend + ":" + name
        result[key] = {
            "implementation": "external_adapter",
            "verification": "unverified",
            "state": "needs_setup",
            "backend": backend,
            "method": method,
            "source": SOURCES[backend],
            "weights_license": "audit_pending",
        }
    for backend, methods in BACKEND_METHODS.items():
        for name in methods:
            result[backend + ":" + name] = {
                "implementation": "external_adapter",
                "verification": "unverified",
                "state": "needs_setup",
                "source": SOURCES[backend],
                "requires": "固定外部版本、兼容运行依赖和明确模型配置；非标量输出须先拟合分类器",
            }
    for name in ("multifeature", "s5", "language_moe", "irm"):
        result[name] = {
            "implementation": "native_pipeline",
            "verification": "unverified",
            "reference_review": "pending",
            "state": "needs_setup",
            "requires": "显式模型／专家或非 test 拟合产物",
        }
    return result


def backend_runtime(backend, module_file, expected_revision=None):
    """核验实际源码位置与 Git HEAD；wheel 版本不冒充审查过的 commit。"""
    import hashlib
    import subprocess
    import sys
    from importlib.metadata import PackageNotFoundError, version

    path = Path(module_file).resolve()
    revision, dirty = None, None
    repository = next((p for p in path.parents if (p / ".git").exists()), None)
    if repository is not None:
        try:
            remote = (
                subprocess.check_output(
                    ["git", "-C", str(repository), "remote", "get-url", "origin"],
                    text=True,
                    timeout=10,
                )
                .strip()
                .rstrip("/")
                .removesuffix(".git")
            )
            if remote.casefold() != SOURCES[backend]["repository"].casefold():
                raise ValueError("外层项目仓库不是后端源码仓库")
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(repository),
                    "ls-files",
                    "--error-unmatch",
                    str(path.relative_to(repository)),
                ],
                text=True,
                timeout=10,
                stderr=subprocess.DEVNULL,
            )
            revision = subprocess.check_output(
                ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True, timeout=10
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "-C", str(repository), "status", "--porcelain", "--untracked-files=no"],
                    text=True,
                    timeout=10,
                ).strip()
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            revision, dirty = None, None
    if expected_revision and (revision != expected_revision or dirty is not False):
        raise ValueError("外部后端的实际 commit 或工作树与要求不一致")
    try:
        installed_version = version(backend)
    except PackageNotFoundError:
        installed_version = None
    dependencies = {}
    for name in ("torch", "transformers", "numpy", "nltk", "flair", "datasets", "accelerate"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {
        "backend": backend,
        "version": installed_version,
        "python": sys.version,
        "dependencies": dependencies,
        "module_path": str(path),
        "module_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "git_revision": revision,
        "tracked_source_modified": dirty,
        "catalog_revision_verified": revision == SOURCES[backend]["revision"] and dirty is False,
        "official_equivalence_verified": False,
    }


def load_external(name, kwargs, spec):
    from opendetectrl.adapters.worker import ExternalDetector

    backend, method = EXTERNAL_METHODS[name]
    if backend == "imgtb":
        raise FileNotFoundError(
            "IMGTB 实验模板尚需专用接口审查；不以代理算法冒充 S5 或语言专家混合"
        )
    options = dict(kwargs)
    python = options.pop("worker_python", None)
    return ExternalDetector(
        backend=backend,
        method=method,
        kwargs=options,
        python=python,
        expected_revision=options.pop("expected_revision", None),
        batch_size=spec.batch_size,
        seed=spec.seed,
        max_attempts=spec.max_attempts,
    )
