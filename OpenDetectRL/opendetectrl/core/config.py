"""Central configuration: cache directories and model download paths.

All HuggingFace model downloads are cached under ``~/.cache/opendetectrl/``
instead of the default HF cache location, keeping OpenDetectRL's data and
models in one place.
"""
import os

# Root cache for everything OpenDetectRL-related.
CACHE_ROOT = os.path.expanduser("~/.cache/opendetectrl")

# Sub-directories. 模型缓存可通过 OPENDTRL_MODEL_CACHE 覆盖，
# 例如指向配额更大的 /data 路径（home 目录配额有限）。
MODEL_CACHE_DIR = os.getenv(
    "OPENDTRL_MODEL_CACHE", os.path.join(CACHE_ROOT, "models")
)
DATASET_CACHE_ROOT = os.path.join(CACHE_ROOT, "datasets")

# 代理模型：所有需要因果 LM 的检测器 / 攻击器默认统一使用 Qwen3 家族
# （同一 tokenizer，多模型方法之间可直接比对 token 级打分）。
# 主代理模型可通过 OPENDTRL_PROXY_MODEL 覆盖。
DEFAULT_PROXY_MODEL = os.getenv("OPENDTRL_PROXY_MODEL", "Qwen/Qwen3-4B")
# Binoculars 观察者：与执行者（DEFAULT_PROXY_MODEL）配对的 base 模型。
DEFAULT_OBSERVER_MODEL = "Qwen/Qwen3-4B-Base"
# 多模型检测器（Sniffer / Ghostbuster / LLMDet）的辅助小模型。
DEFAULT_AUX_MODELS = ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B")

# 所有检测器共用的运行参数；核心算法参数仍由各检测器定义。
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 0
DEFAULT_MAX_ATTEMPTS = 10

# 正式检测器评估的统一采样口径：英文 48 组，每个 train/test 划分各 2400 条。
DEFAULT_EVAL_LANGUAGES = ("en",)
DEFAULT_EVAL_N_PER_GROUP = 50

# Ensure directories exist.
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
os.makedirs(DATASET_CACHE_ROOT, exist_ok=True)

# Redirect HuggingFace downloads to our cache directory.
# This affects all ``from_pretrained`` / ``load_dataset`` calls that don't
# explicitly pass ``cache_dir``.
os.environ.setdefault("HF_HOME", MODEL_CACHE_DIR)
os.environ.setdefault("HF_DATASETS_CACHE", DATASET_CACHE_ROOT)


def resolve_model_path(repo_id: str) -> str:
    """Return the cached local snapshot of ``repo_id`` in :data:`MODEL_CACHE_DIR`.

    Falls back to ``repo_id`` itself when the model is not cached (or
    ``huggingface_hub`` is unavailable), so callers can pass the result
    straight to ``from_pretrained``.
    """
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id, cache_dir=MODEL_CACHE_DIR, local_files_only=True
        )
    except Exception:
        return repo_id
