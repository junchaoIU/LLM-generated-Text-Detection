#!/bin/bash
#SBATCH --job-name=odrl_en_balanced
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=examples/results/slurm-%j.out

# DetectRL-X 英文子集 + domain × model × language × label 均等采样
# （统一默认 n_per_group=50、seed=0），train/test 各 2400 条。

source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${OPENDTRL_CONDA_ENV:-opendetectrl}"

# 修复集群 SSL 证书路径（否则 HF 请求全部失败），并允许运行时补下载。
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export HF_HUB_DISABLE_XET=1

# 模型缓存放到 /data（home 目录配额有限）。
export OPENDTRL_MODEL_CACHE="${OPENDTRL_MODEL_CACHE:-$HOME/.cache/opendetectrl/models}"

cd "${OPENDTRL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

python examples/evaluate_detectrl_x.py \
    --languages en \
    --output-dir examples/results
