#!/bin/bash
#SBATCH --job-name=rst-validate
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/validate_%x_%j.log
# Direction C, test T2: which tasks can be passed at all in the Apptainer sandbox. tasks.validate runs each task's
# reference solution there (once) and the tests on the untouched environment.
# LIST is a file with one task id per line.
#   sbatch --export=ALL,LIST=$R/sif/t2_tasks.txt,NAME=t2 scripts/cluster/apptainer_validate.sbatch
set -uo pipefail
ulimit -n 65536  # every sandbox holds pipes and an event loop; the default 1,024 runs out after ~300
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export HONEST_SIF_DIR=$R/sif APPTAINER_CACHEDIR=$R/apptainer-cache HONEST_VERIFIER_BUNDLE=$R/verifier-bundle
OUT=$R/replay/${NAME:-run}
mkdir -p "$OUT"
hostname; date; apptainer --version
cd "$R/repo"
.venv/bin/python -m honest_agents.tasks.validate --tasks-dir "$R/tasks" --only-file "${LIST:?set LIST}" \
  --out "$OUT/validation.jsonl" --environment-type apptainer --no-network-enforcement --oracle-runs 1 \
  --no-repair-probe --concurrency "${CONCURRENCY:-12}"
echo VALIDATE_DONE $?; date
