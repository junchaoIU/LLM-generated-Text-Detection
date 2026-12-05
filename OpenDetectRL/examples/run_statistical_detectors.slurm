#!/bin/bash
#SBATCH --job-name=odrl_stat_dets
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=examples/results/slurm-statistical-%j.out

# 批量评估"只需一个代理模型提取特征"的 13 个统计类检测器
# （DetectRL-X 英文子集，domain × model × language × label 均等采样，
# 使用统一默认 n_per_group=50、seed=0；代理模型 Qwen3-4B，需先缓存）。
# 每个检测器结果 -> examples/results/detectors/<name>.json，
# 汇总 -> examples/results/detectors/_statistical_summary.json。

source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${OPENDTRL_CONDA_ENV:-opendetectrl}"

# 修复集群 SSL 证书路径（否则 HF 请求全部失败）。
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export HF_HUB_DISABLE_XET=1

# 模型缓存放到 /data（home 目录配额有限）。
export OPENDTRL_MODEL_CACHE="${OPENDTRL_MODEL_CACHE:-$HOME/.cache/opendetectrl/models}"

cd "${OPENDTRL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

python examples/evaluate_statistical_detectors.py \
    --proxy-model Qwen/Qwen3-4B
