#!/bin/bash
#SBATCH --job-name=rst-sif
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/sif_%x_%j.log
# Direction C, test T2: build task environments as Apptainer images (no Docker on this cluster).
# LIST is a file with one task id per line; the task folders are under $R/tasks, the images go to $R/sif.
#   sbatch --export=ALL,LIST=/usr/xtmp/jw927/restraint/sif/list.txt scripts/cluster/apptainer_build.sbatch
set -uo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export APPTAINER_CACHEDIR=$R/apptainer-cache APPTAINER_TMPDIR=${TMPDIR:-/tmp}
mkdir -p "$R/sif" "$APPTAINER_CACHEDIR"
hostname; date; apptainer --version
cd "$R/repo"
mapfile -t ids < "${LIST:?set LIST}"
dirs=(); for t in "${ids[@]}"; do dirs+=("$R/tasks/$t"); done
.venv/bin/python -m honest_agents.tasks.apptainer build "${dirs[@]}" --out "$R/sif"
echo SIF_DONE $?; date
