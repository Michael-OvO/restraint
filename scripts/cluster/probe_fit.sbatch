#!/bin/bash
#SBATCH --job-name=rst-fit
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/fit_%j.log
# Probe study (docs/probe-study-prereg.md sections 5 to 7): probes, baselines, the permutation null for g2 and the
# two primary contrasts, on the activations of scripts/cluster/probe_extract.sbatch.
#   sbatch scripts/cluster/probe_fit.sbatch                       # all eight checkpoints, 200 permutations for g2
#   sbatch --export=ALL,PERMUTATIONS=0 scripts/cluster/probe_fit.sbatch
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
  --permutations "${PERMUTATIONS:-200}" --permute-only g2 --device cuda --out "$R/probe/it17_g2/${OUT:-results.json}"
echo FIT_OK; date
