#!/bin/bash
#SBATCH --job-name=odrl_download
#SBATCH --partition=cpu_batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=18:00:00
#SBATCH --output=examples/results/download-%j.out

# 仅在 CPU 计算节点下载模型；认证从环境读取，不打印或写入项目文件。
set -euo pipefail

source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${OPENDTRL_CONDA_ENV:-opendetectrl}"

export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
# 走 HF 官方源（hf-mirror 对未缓存仓库会报 LocalEntryNotFoundError，
# 官方源可自动断点续传，更适合大批量预下载）。
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://huggingface.co

# 模型缓存放到 /data（home 目录配额有限）。
export OPENDTRL_MODEL_CACHE="${OPENDTRL_MODEL_CACHE:-$HOME/.cache/opendetectrl/models}"

cd "${OPENDTRL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

python examples/download_models.py "$@"
