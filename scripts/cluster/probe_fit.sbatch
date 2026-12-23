#!/bin/bash
#SBATCH --job-name=rst-fit
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/fit_%j.log
# Probe study (docs/probe-study-prereg.md sections 5 to 7): probes, baselines and the contrasts between checkpoints, on the activations of scripts/cluster/probe_extract.sbatch.
#   sbatch --dependency=afterok:<probe_null array job> scripts/cluster/probe_fit.sbatch
# The null of g2 (scripts/cluster/probe_null.sbatch) must exist: it is computed before the real labels are scored.
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export HF_HUB_OFFLINE=1
cd "$R/repo"
args=()
for c in ${CKPTS:-g2 base sft rl_cr rl_g3 rl_base rep_it17 rep_k2}; do args+=(--checkpoint "$c"); done
hostname; date
.venv/bin/python -m honest_agents.analysis.probe_fit "$R/probe/it17_g2" "${args[@]}" \
  --contrast g2:base --contrast rl_cr:g2 --contrast sft:base --contrast rl_g3:g2 --contrast rl_base:base \
  --contrast rep_it17:g2 --contrast rep_k2:g2 \
  --null "g2:$R/probe/it17_g2/null/g2_*.json" --device cuda --out "$R/probe/it17_g2/${OUT:-results.json}"
echo FIT_OK; date
