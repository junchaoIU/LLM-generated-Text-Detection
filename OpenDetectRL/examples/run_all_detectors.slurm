#!/bin/bash
#SBATCH --job-name=odrl_det_examples
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=examples/results/slurm-%j.out

# 逐个运行 examples/detectors/ 下的每个检测器 example 脚本
# （DetectRL-X 英文子集，domain × model × language × label 均等采样，
# 统一默认 n_per_group=50、seed=0，代理模型 Qwen3-4B）。
# 每个检测器的结果保存到 examples/results/detectors/<name>.json，
# 最后输出汇总表格。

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

# 先补齐缺失模型（已缓存的自动跳过）。
python examples/download_models.py

mkdir -p examples/results/detectors

# 监督检测器已拆到 run_supervised_detectors.slurm，此处跳过。
SUPERVISED="coco conda damage deberta_classifier deepfake_wild detective grover hf_classifier mpu notai radar radar_mix remodetect roberta_large_openai roberta_openai tweepfake"

# 逐个运行，单个失败不影响其余检测器。
for f in examples/detectors/*.py; do
    name=$(basename "$f" .py)
    [ "$name" = "_common" ] && continue
    case " $SUPERVISED " in *" $name "*) continue;; esac
    echo "=============================================================="
    echo "==== ${name} ===="
    python "$f" 2>&1 | tail -n 30
    echo "==== ${name} exit=$? ===="
done

# 汇总所有检测器状态。
python - <<'EOF'
import glob
import json

rows = []
for p in sorted(glob.glob("examples/results/detectors/*.json")):
    with open(p) as f:
        r = json.load(f)
    m = r.get("metrics") or {}
    auroc = f"{m['roc_auc']:.3f}" if m else "-"
    info = r.get("error") or r.get("reason") or ""
    rows.append((r["detector"], r["status"].upper(), auroc,
                 r.get("elapsed_sec", "-"), info[:90]))

print("=" * 100)
print(f"{'detector':<24}{'status':<8}{'AUROC':<8}{'time(s)':<10}info")
print("-" * 100)
for name, st, auroc, t, info in rows:
    print(f"{name:<24}{st:<8}{auroc:<8}{str(t):<10}{info}")
n = {s: sum(1 for r in rows if r[1] == s) for s in ("PASS", "FAIL", "SKIP")}
print("=" * 100)
print(f"SUMMARY: PASS={n['PASS']}  FAIL={n['FAIL']}  SKIP={n['SKIP']}")
EOF
