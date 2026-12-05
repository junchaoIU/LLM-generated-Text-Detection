#!/bin/bash
# Submit: sbatch examples/run_on_a100.slurm
#SBATCH --job-name=odrl-drx
#SBATCH --partition=a100_batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=examples/results/slurm-%j.out

set -e
source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${OPENDTRL_CONDA_ENV:-opendetectrl}"
cd "${OPENDTRL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

# No external network on compute nodes: fail fast on missing models.
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p examples/results
# 统一默认采样：英文，每组 50 条，train/test 各 2400 条，seed=0。
python examples/evaluate_detectrl_x.py
