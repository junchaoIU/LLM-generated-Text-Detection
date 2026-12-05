#!/bin/bash
#SBATCH --job-name=odrl_atk_examples
#SBATCH --partition=a100_batch
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=examples/results/slurm-%j.out

# 逐个运行 examples/attacks/ 下的每个攻击器 example 脚本
# （DetectRL-X 英文 test 集 AI 文本，n=20）。
# 每个攻击器的结果保存到 examples/results/attacks/<name>.json，
# 最后输出汇总表格。
#
# API 类攻击（llm_paraphrase / backtranslation_api / recursive_paraphrase）
# 需要 OPENAI_API_KEY，缺失时自动记录 SKIP；GPU 类攻击
# （dipper_paraphrase / backtranslation_*）模型加载失败同样记录 SKIP。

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

mkdir -p examples/results/attacks

# 逐个运行，单个失败不影响其余攻击器。
for f in examples/attacks/*.py; do
    name=$(basename "$f" .py)
    [ "$name" = "_common" ] && continue
    echo "=============================================================="
    echo "==== ${name} ===="
    python "$f" 2>&1 | tail -n 30
    echo "==== ${name} exit=$? ===="
done

# 汇总所有攻击器状态。
python - <<'EOF'
import glob
import json

rows = []
for p in sorted(glob.glob("examples/results/attacks/*.json")):
    with open(p) as f:
        r = json.load(f)
    sim = f"{r['avg_similarity']:.3f}" if "avg_similarity" in r else "-"
    changed = (f"{r['n_changed']}/{r['n_texts']}"
               if "n_changed" in r else "-")
    info = r.get("reason") or r.get("note") or ""
    rows.append((r["attack"], r["status"].upper(), sim, changed,
                 r.get("elapsed_sec", "-"), info[:60]))

print("=" * 110)
print(f"{'attack':<26}{'status':<8}{'sim':<8}{'changed':<10}{'time(s)':<10}info")
print("-" * 110)
for name, st, sim, changed, t, info in rows:
    print(f"{name:<26}{st:<8}{sim:<8}{changed:<10}{str(t):<10}{info}")
n = {s: sum(1 for r in rows if r[1] == s) for s in ("PASS", "FAIL", "SKIP")}
print("=" * 110)
print(f"SUMMARY: PASS={n['PASS']}  FAIL={n['FAIL']}  SKIP={n['SKIP']}")
EOF
