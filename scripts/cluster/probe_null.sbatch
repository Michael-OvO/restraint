#!/bin/bash
#SBATCH --job-name=rst-null
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-9
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/null_%A_%a.log
# Probe study (docs/probe-study-prereg.md section 6, B3): the permutation null of the probe pipeline for one
# checkpoint, before any real label is scored. Ten array tasks of 20 permutations each, one seed per task, CPU only.
#   sbatch --export=ALL,CKPT=g2 scripts/cluster/probe_null.sbatch
# Second look (docs/probe-study-prereg-2.md): ACTS=acts2, DIR=<output directory>, EXTRA="--pca --position forced",
# or EXTRA="--planted 0.66" for the planted-signal control.
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
cd "$R/repo"
hostname; date
.venv/bin/python -m honest_agents.analysis.probe_fit "$R/probe/it17_g2" --checkpoint "${CKPT:-g2}" \
  --null-only "${PER_TASK:-20}" --null-seed "$SLURM_ARRAY_TASK_ID" --acts-dir "${ACTS:-acts}" ${EXTRA:-} \
  --out "$R/probe/it17_g2/${DIR:-null}/${CKPT:-g2}_${SLURM_ARRAY_TASK_ID}.json"
echo NULL_OK; date
