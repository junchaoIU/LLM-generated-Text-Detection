#!/bin/bash
#SBATCH --job-name=odrl_smoke
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=30:00
#SBATCH --output=examples/results_smoke/slurm-%j.out

# 冒烟测试：验证 数据加载 -> 均等采样 -> 检测器 -> 报告 全流程。

source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${OPENDTRL_CONDA_ENV:-opendetectrl}"

export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export HF_HUB_DISABLE_XET=1
export OPENDTRL_MODEL_CACHE="${OPENDTRL_MODEL_CACHE:-$HOME/.cache/opendetectrl/models}"

cd "${OPENDTRL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

python examples/evaluate_detectrl_x.py \
    --languages en \
    --n-per-group 2 \
    --detectors stylometric roberta_openai \
    --output-dir examples/results_smoke
