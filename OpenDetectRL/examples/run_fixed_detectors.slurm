#!/bin/bash
#SBATCH --job-name=odrl_checked_gpu
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=examples/results/slurm-checked-%j.out

# 验证已做官方源码对照的 README 检测器；可用位置参数指定其中一部分。
# DetectRL-X 英文子集，每组 50 条、seed=0；train/test 各 2400 条。
# 首轮统一 batch_size=1 防止大词表 logits 显存峰值；库默认仍为 32。
# 每个检测器独立进程、独立结果目录；仅测试通过不自动勾选文档。
set -euo pipefail

source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${OPENDTRL_CONDA_ENV:-opendetectrl}"

export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export HF_HUB_DISABLE_XET=1
export OPENDTRL_MODEL_CACHE="${OPENDTRL_MODEL_CACHE:-$HOME/.cache/opendetectrl/models}"
export OPENDTRL_PROXY_MODEL="${OPENDTRL_PROXY_MODEL:-Qwen/Qwen3-4B}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

cd "${OPENDTRL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

# 依赖的权重应由预下载作业补齐；GPU 时间只用于离线推理。
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c 'import torch; assert torch.cuda.is_available(), "未分配可用 CUDA GPU"'

DETECTORS=("$@")
if [ "${#DETECTORS[@]}" -eq 0 ]; then
    DETECTORS=(log_likelihood rank log_rank entropy detect_gpt fast_detect_gpt npr lrr binoculars)
fi
RESULT_ROOT="examples/results/${RESULT_TAG:-gpu_checked}_${SLURM_JOB_ID}"
if [ "${MODEL_PRESET:-default}" = "official" ]; then
    # 独立官方模型预设，不继承提交终端中可能残留的 Llama/Qwen 覆盖。
    MODEL_ARGS=(--model-preset official)
else
    MODEL_ARGS=(--model-preset "${MODEL_PRESET:-default}" --proxy-model "$OPENDTRL_PROXY_MODEL")
    if [ -n "${OPENDTRL_OBSERVER_MODEL:-}" ]; then
        MODEL_ARGS+=(--observer-model "$OPENDTRL_OBSERVER_MODEL")
    fi
    if [ -n "${OPENDTRL_PERFORMER_MODEL:-}" ]; then
        MODEL_ARGS+=(--performer-model "$OPENDTRL_PERFORMER_MODEL")
    fi
    if [ -n "${OPENDTRL_FAST_SAMPLING_MODEL:-}" ]; then
        MODEL_ARGS+=(--fast-sampling-model "$OPENDTRL_FAST_SAMPLING_MODEL")
    fi
    if [ -n "${OPENDTRL_FAST_SCORING_MODEL:-}" ]; then
        MODEL_ARGS+=(--fast-scoring-model "$OPENDTRL_FAST_SCORING_MODEL")
    fi
fi
# 默认值读取共享配置，显式环境变量只用于独立标注的对照实验。
if [ "${EVAL_FULL_DATASET:-0}" = "1" ]; then
    SAMPLING_ARGS=(--full-dataset)
else
    N_PER_GROUP="${N_PER_GROUP:-$(python -c 'from opendetectrl.core.config import DEFAULT_EVAL_N_PER_GROUP; print(DEFAULT_EVAL_N_PER_GROUP)')}"
    SAMPLING_ARGS=(--n-per-group "$N_PER_GROUP")
fi
if [ -n "${EVAL_DOMAINS:-}" ]; then
    read -r -a DOMAIN_VALUES <<< "$EVAL_DOMAINS"
    SAMPLING_ARGS+=(--domains "${DOMAIN_VALUES[@]}")
fi
if [ "${SAVE_SCORES:-0}" = "1" ]; then
    SAMPLING_ARGS+=(--save-scores)
fi
failed=()
for d in "${DETECTORS[@]}"; do
    if python -u examples/evaluate_detectrl_x.py \
        --detectors "$d" --languages en "${SAMPLING_ARGS[@]}" \
        --batch-size "${BATCH_SIZE:-1}" --seed 0 --max-attempts 10 \
        "${MODEL_ARGS[@]}" --output-dir "${RESULT_ROOT}/${d}"; then
        printf '检测器 %s 完成\n' "$d"
    else
        status=$?
        printf '检测器 %s 失败，退出码 %s\n' "$d" "$status"
        failed+=("$d")
    fi
done
# 账号提交额度不足时，将官方对照串行放在同一 GPU 作业；失败也继续对照。
if [ "${RUN_OFFICIAL_AFTER:-0}" = "1" ]; then
    if MODEL_PRESET=official RUN_OFFICIAL_AFTER=0 \
        RESULT_TAG="${OFFICIAL_RESULT_TAG:-${RESULT_TAG:-gpu_checked}_official}" \
        bash "$0" "${DETECTORS[@]}"; then
        printf '官方模型对照完成\n'
    else
        failed+=(official_followup)
    fi
fi
if [ "${#failed[@]}" -ne 0 ]; then
    printf '失败检测器：%s\n' "${failed[*]}"
    exit 1
fi
printf '本轮全部检测器运行完成，结果目录：%s\n' "$RESULT_ROOT"