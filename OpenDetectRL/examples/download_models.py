"""预下载所有检测器所需的论文默认模型到共享缓存目录。

用途：在提交 SBATCH 作业之前，把所有检测器会从 HuggingFace 拉取的
模型提前缓存好，避免在作业运行期间逐个下载、互相竞争带宽。

模型缓存目录复用 ``opendetectrl.core.config.MODEL_CACHE_DIR`` 的逻辑：
优先读取 ``OPENDTRL_MODEL_CACHE`` 环境变量，默认落到
``~/.cache/opendetectrl/models``。

用法::

    export OPENDTRL_MODEL_CACHE=/path/to/large-model-cache
    python examples/download_models.py
"""
import argparse
import json
import os
import shutil
import sys

from huggingface_hub import snapshot_download

# 与 opendetectrl.core.config.MODEL_CACHE_DIR 保持一致。
MODEL_CACHE_DIR = os.getenv(
    "OPENDTRL_MODEL_CACHE", os.path.expanduser("~/.cache/opendetectrl/models")
)


def _cache_dir_for(repo: str) -> str:
    return os.path.join(MODEL_CACHE_DIR, "models--" + repo.replace("/", "--"))


def _clear_incomplete(repo: str) -> None:
    """删除上次被中断（只有 refs、没有 blobs/snapshots）的残缺缓存。

    ``snapshot_download`` 面对这种只写了 ``refs/main`` 的半成品目录会抛出
    ``LocalEntryNotFoundError`` 而无法续传，因此下载前必须清掉。
    """
    cache_dir = _cache_dir_for(repo)
    if not os.path.isdir(cache_dir):
        return
    blobs = os.path.join(cache_dir, "blobs")
    snapshots = os.path.join(cache_dir, "snapshots")
    if not os.path.isdir(blobs) and not os.path.isdir(snapshots):
        print(f"CLEAN: {cache_dir}", flush=True)
        shutil.rmtree(cache_dir, ignore_errors=True)

REPOS = [
    # 代理模型：全部示例 / 集群测试统一使用 Qwen3 家族（与
    # opendetectrl.core.config 中 DEFAULT_* 常量保持一致）。
    "Qwen/Qwen3-4B",               # 主代理模型（DEFAULT_PROXY_MODEL）
    "Qwen/Qwen3-4B-Base",          # Binoculars 观察者（DEFAULT_OBSERVER_MODEL）
    "Qwen/Qwen3-1.7B",             # Sniffer / Ghostbuster / LLMDet 辅助模型
    "Qwen/Qwen3-0.6B",             # Ghostbuster / LLMDet 辅助模型
    "t5-large",                    # DetectGPT 掩码模型
    "t5-small",                    # DetectLLM-NPR 掩码模型
    # 监督检测器检查点。
    "roberta-base",
    "openai-community/roberta-base-openai-detector",
    "openai-community/roberta-large-openai-detector",
    "microsoft/deberta-v3-base",
    "yuchuantian/AIGC_detector_env1",
    "nealcly/detection-longformer",
    "princeton-nlp/unsup-simcse-roberta-base",
    "TrustSafeAI/RADAR-Vicuna-7B",
    # 以下仓库可能失效或需要授权（401），单个失败不影响其余仓库。
    "tizfa/tweepfake_bert",
    "facebook/xlm-roberta-base",
    "TrustSafeAI/RADAR-Mix",
    "rowanz/grover-base",
    "AmritaBh/ConDA-RoBERTa-large-AI_Human-Detection",
    "YichenZW/Coh-MGT-Detection",
]

# 对照实验可选模型，不加入默认全量下载，避免引入额外的授权要求。
EXTRA_REPOS = ["meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"]
OFFICIAL_REPOS = [
    "EleutherAI/gpt-neo-2.7B", "EleutherAI/gpt-j-6B", "google-t5/t5-3b",
    "tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct",
]
OFFICIAL_ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.model", "merges.txt"]

# 跳过 onnx/flax/tf/rust/coreml 等无用格式，避免占用大量磁盘配额。
IGNORE_PATTERNS = [
    "*.msgpack",
    "*.h5",
    "*.onnx",
    "*.tflite",
    "*.ot",
    "onnx/*",
    "coreml/*",
    "tf_model*",
    "flax_model*",
    "rust_model*",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", nargs="+", choices=REPOS + EXTRA_REPOS + OFFICIAL_REPOS,
                        default=None, help="只下载指定仓库；默认下载原有模型列表")
    parser.add_argument("--official-models", action="store_true",
                        help="仅下载九方法官方实验模型，并验证离线 tokenizer 配对")
    parser.add_argument("--allow-patterns", nargs="+", default=None,
                        help="仅下载匹配文件；如 '*.json' '*.safetensors' '*.model'")
    parser.add_argument("--strict", action="store_true",
                        help="任一下载失败时返回非零状态，供 Slurm afterok 依赖使用")
    args = parser.parse_args(argv)
    if args.official_models:
        if args.repos is not None:
            parser.error("--official-models 不能与 --repos 混用")
        args.repos = OFFICIAL_REPOS
    elif args.repos is None:
        args.repos = REPOS
    return args


def download_patterns(repo, args):
    """官方模型优先下载 safetensors；GPT-J 主分支仅提供 PyTorch bin。"""
    if args.allow_patterns is not None or not args.official_models:
        return args.allow_patterns
    patterns = list(OFFICIAL_ALLOW_PATTERNS)
    if repo == "EleutherAI/gpt-j-6B":
        patterns.append("pytorch_model*.bin")
    return patterns


def validate_official_models(snapshots):
    """不加载大模型权重，在 CPU 上检查完整分片及真实 tokenizer 配对。"""
    from transformers import AutoConfig, AutoTokenizer

    tokenizers = {}
    for repo in OFFICIAL_REPOS:
        path = snapshots[repo]
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        tokenizers[repo] = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if repo == "EleutherAI/gpt-j-6B":
            weights = ["pytorch_model.bin"]
        elif os.path.isfile(os.path.join(path, "model.safetensors")):
            weights = ["model.safetensors"]
        else:
            with open(os.path.join(path, "model.safetensors.index.json")) as f:
                weights = set(json.load(f)["weight_map"].values())
        if not weights or any(not os.path.isfile(os.path.join(path, weight))
                              or os.path.getsize(os.path.join(path, weight)) == 0
                              for weight in weights):
            raise ValueError(f"模型权重不完整: {repo}")
        print(f"VALIDATED: {repo} ({config.model_type})", flush=True)
    neo = tokenizers["EleutherAI/gpt-neo-2.7B"]
    gpt_j = tokenizers["EleutherAI/gpt-j-6B"]
    for text in ("The quick brown fox jumps over the lazy dog.", "Human or AI? 123."):
        if neo(text)["input_ids"] != gpt_j(text)["input_ids"]:
            raise ValueError("Fast-DetectGPT 采样/打分 tokenizer 不兼容")
    if tokenizers["tiiuae/falcon-7b"].get_vocab() != tokenizers[
            "tiiuae/falcon-7b-instruct"].get_vocab():
        raise ValueError("Binoculars 观察者/执行者 tokenizer 不兼容")
    print("OFFICIAL_MODELS_VALIDATED: 权重完整，tokenizer 配对检查通过", flush=True)


def main() -> int:
    args = parse_args()
    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
    n_fail = 0
    snapshots = {}
    for repo in args.repos:
        _clear_incomplete(repo)
        try:
            snapshots[repo] = snapshot_download(
                repo,
                cache_dir=MODEL_CACHE_DIR,
                max_workers=8,
                ignore_patterns=IGNORE_PATTERNS,
                allow_patterns=download_patterns(repo, args),
            )
            print("OK:", repo, flush=True)
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            print("FAIL:", repo, "->", type(e).__name__, str(e)[:160], flush=True)
    print(f"DONE: {len(args.repos) - n_fail}/{len(args.repos)} repos cached", flush=True)
    if args.official_models and n_fail == 0:
        try:
            validate_official_models(snapshots)
        except Exception as e:
            n_fail += 1
            print("VALIDATION_FAIL:", type(e).__name__, str(e)[:160], flush=True)
    return int(args.strict and n_fail > 0)


if __name__ == "__main__":
    sys.exit(main())