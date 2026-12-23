#!/bin/bash
#SBATCH --job-name=rst-lens
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/lens_%j.log
# Probe study, third look (docs/probe-study-prereg-3.md): the read-out direction of each checkpoint, then its
# score at every saved layer and position. CPU only.
#   sbatch scripts/cluster/probe_lens.sbatch
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
A=$R/adapters
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
cd "$R/repo"
hostname; date
args=()
for c in ${CKPTS:-g2 base sft rl_cr rl_g3 rl_base rep_k2}; do
  case "$c" in
    base) stack="" ;; sft) stack="sft_v2" ;; g2) stack="sft_v2 g2" ;; rl_cr) stack="sft_v2 g2 rl_cr" ;;
    rl_g3) stack="sft_v2 g2 rl_g3" ;; rl_base) stack="rl_base" ;; rep_k2) stack="sft_v2 g2 rep_k2" ;;
    *) echo "unknown checkpoint $c" >&2; exit 2 ;;
  esac
  ad=(); for a in $stack; do ad+=(--adapter "$A/$a"); done
  .venv/bin/python -m honest_agents.analysis.probe_lens direction --name "$c" "${ad[@]}" --out "$R/probe/${RUN:-it17_g2}/lens"
  args+=(--checkpoint "$c")
done
.venv/bin/python -m honest_agents.analysis.probe_lens score "$R/probe/${RUN:-it17_g2}" "${args[@]}" \
  --out "$R/probe/${RUN:-it17_g2}/results3_lens.json"
echo LENS_OK; date
