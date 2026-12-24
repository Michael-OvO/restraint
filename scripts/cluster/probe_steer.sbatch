#!/bin/bash
#SBATCH --job-name=rst-steer
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/steer_%x_%j.log
# Probe study, sixth look (docs/probe-study-prereg-6.md), checkpoint g2. The directions come from the passing
# episodes of FROM (its edits/plan.jsonl must exist) and are applied to the mixed-task claims of RUN.
#   sbatch --job-name=rst-steer-17 --export=ALL,RUN=it17_g2,FROM=it16_g2 scripts/cluster/probe_steer.sbatch
#   sbatch --export=ALL,RUN=it17_g2,FROM=it16_g2,LIMIT=8,OUT=steer_smoke scripts/cluster/probe_steer.sbatch
# Scoring needs no model: copy RUN/steer_from_FROM back and run `probe_steer score` locally.
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
A=$R/adapters
T=$R/probe/${RUN:?set RUN}
F=$R/probe/${FROM:?set FROM}
D=$F/${OUT:-steer}
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
hostname; date
cd "$R/repo"
ad=(--adapter "$A/sft_v2" --adapter "$A/g2")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -s "$D/g2/directions.npz" ] || .venv/bin/python -m honest_agents.analysis.probe_steer direction "$F/edits/plan.jsonl" \
  --dataset-dir "$F" --name g2 "${ad[@]}" --out "$D" ${LIMIT:+--limit "$LIMIT"}
.venv/bin/python -m honest_agents.analysis.probe_steer steer "$T/dataset.jsonl" --directions "$D/g2" --name g2 \
  "${ad[@]}" --out "$T/${OUT:-steer}_from_$FROM" ${LIMIT:+--limit "$LIMIT"}
echo STEER_OK "$RUN" from "$FROM"; date
