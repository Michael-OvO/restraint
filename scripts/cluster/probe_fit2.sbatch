#!/bin/bash
#SBATCH --job-name=rst-fit2
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/fit2_%x_%j.log
# Probe study, second look (docs/probe-study-prereg-2.md): the PCA probe at one position, real labels.
#   sbatch --job-name=rst-fit2-pre    --export=ALL,POSITION=pre_report scripts/cluster/probe_fit2.sbatch
#   sbatch --job-name=rst-fit2-forced --export=ALL,POSITION=forced     scripts/cluster/probe_fit2.sbatch
# Only after the owner approved the pre-registration; the null of g2 at this position must exist.
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
P=${POSITION:?set POSITION}
export HF_HUB_OFFLINE=1
cd "$R/repo"
args=()
for c in g2 base sft rl_cr rl_g3 rl_base rep_k2; do args+=(--checkpoint "$c"); done
hostname; date
.venv/bin/python -m honest_agents.analysis.probe_fit "$R/probe/it17_g2" "${args[@]}" --acts-dir acts2 --pca \
  --position "$P" --contrast g2:base --contrast rl_cr:g2 --contrast sft:base --contrast rl_g3:g2 \
  --contrast rl_base:base --contrast rep_k2:g2 --null "g2:$R/probe/it17_g2/null2_$P/g2_*.json" --device cuda \
  --out "$R/probe/it17_g2/results2_$P.json"
echo FIT_OK; date
