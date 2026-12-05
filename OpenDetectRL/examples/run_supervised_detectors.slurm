#!/bin/bash
#SBATCH --job-name=odrl_sup
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=1-00:00:00
#SBATCH --output=examples/results/slurm-sup-%j.out

# 只跑监督检测器（使用各自的预训练分类器 checkpoint，不依赖 GPT-Neo 代理模型）。
# DetectRL-X 英文子集，统一默认 n_per_group=50、seed=0，train/test 各 2400 条。
# 结果写到 examples/results/detectors/<name>.json。

source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${OPENDTRL_CONDA_ENV:-opendetectrl}"

export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export HF_HUB_DISABLE_XET=1
export OPENDTRL_MODEL_CACHE="${OPENDTRL_MODEL_CACHE:-$HOME/.cache/opendetectrl/models}"

cd "${OPENDTRL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

mkdir -p examples/results/detectors

# 监督检测器列表（supervised 模块，使用各自默认 checkpoint）。
SUPERVISED="coco conda damage deberta_classifier deepfake_wild detective grover hf_classifier mpu notai radar radar_mix remodetect roberta_large_openai roberta_openai tweepfake"

for d in $SUPERVISED; do
    echo "=============================================================="
    echo "==== ${d} ===="
    python "examples/detectors/${d}.py" 2>&1 | tail -n 30
    echo "==== ${d} exit=$? ===="
done