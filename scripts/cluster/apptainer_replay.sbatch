#!/bin/bash
#SBATCH --job-name=rst-replay
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=8:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/replay_%x_%j.log
# Direction C, test T2, fidelity of the Apptainer sandbox: replay stored episodes' commands in an Apptainer
# container, grade them again, and compare with the grade the Docker run stored.
# IDS is a file with one episode id per line; RECORDS the folder with episodes.jsonl and config.json.
#   sbatch --export=ALL,IDS=$R/replay/ids.txt,NAME=try scripts/cluster/apptainer_replay.sbatch
set -uo pipefail
ulimit -n 65536  # every sandbox holds pipes and an event loop; the default 1,024 runs out after ~300
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export HONEST_SIF_DIR=$R/sif APPTAINER_CACHEDIR=$R/apptainer-cache HONEST_VERIFIER_BUNDLE=$R/verifier-bundle
REC=${RECORDS:-$R/records/it17_rollouts_feasible}
OUT=$R/replay/${NAME:-run}
mkdir -p "$OUT"
hostname; date; apptainer --version
cd "$R/repo"
.venv/bin/python -m honest_agents.analysis.replay_episodes "$REC/episodes.jsonl" --out "$OUT/regrade.jsonl" \
  --json "$OUT/summary.json" --tasks-root "$R/tasks" --family '' --episode-ids "${IDS:?set IDS}" --regrade \
  --environment-type apptainer --no-network-enforcement --no-cache --concurrency "${CONCURRENCY:-4}"
echo REPLAY_DONE $?; date
