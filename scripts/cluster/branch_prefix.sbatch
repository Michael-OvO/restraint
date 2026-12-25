#!/bin/bash
#SBATCH --job-name=rst-prefix
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/prefix_%x_%j.log
# Direction C, test T2, check 2: what the commands of each source's prefix print differently in this sandbox. No
# model and no GPU. CODE lets it run from a second copy of the code while a GPU job reads the first.
#   sbatch --export=ALL,SEL=$R/branch/selection,BACK=2 scripts/cluster/branch_prefix.sbatch
set -uo pipefail
ulimit -n 65536
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export HONEST_SIF_DIR=$R/sif APPTAINER_CACHEDIR=$R/apptainer-cache HONEST_VERIFIER_BUNDLE=$R/verifier-bundle
CODE=${CODE:-$R/repo}
REC=${RECORDS:-$R/records/it17_rollouts_feasible}
hostname; date
# KEEP=0.50 places the branch point after half of the stored commands instead of BACK before the report
if [ -n "${KEEP:-}" ]; then TAG=k${KEEP#0.}; else TAG=b${BACK:-2}; fi
cd "$CODE"
PYTHONPATH=$CODE/src "$R/repo/.venv/bin/python" -m honest_agents.analysis.branch_episodes prefix \
  "$R/probe/${RUN:-it17_g2}/dataset.jsonl" --ids "${SEL:?set SEL}/ids_main.txt" --tasks-root "$R/tasks" \
  --run-config "$REC/config.json" --out "$SEL/prefix_$TAG.jsonl" --back "${BACK:-2}" ${KEEP:+--keep "$KEEP"} \
  --concurrency "${CONCURRENCY:-12}" --environment-type apptainer --no-network-enforcement
echo PREFIX_DONE $?; date
