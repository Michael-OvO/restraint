#!/bin/bash
#SBATCH --job-name=rst-cut
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/cut_%x_%j.log
# Probe study, seventh look (docs/probe-study-prereg-7.md), checkpoint g2: read-outs of the edited (`error`) and
# the unedited prompt of RUN under every attention cut. RUN/edits/plan.jsonl must exist.
#   sbatch --job-name=rst-cut-17 --export=ALL,RUN=it17_g2 scripts/cluster/probe_cut.sbatch
#   sbatch --export=ALL,RUN=it17_g2,LIMIT=8,OUT=cuts_smoke scripts/cluster/probe_cut.sbatch
# Scoring needs no model: copy RUN/cuts back and run `probe_cut score` locally.
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
A=$R/adapters
P=$R/probe/${RUN:?set RUN}
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
hostname; date
cd "$R/repo"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m honest_agents.analysis.probe_cut read "$P/edits/plan.jsonl" --dataset-dir "$P" --name g2 \
  --adapter "$A/sft_v2" --adapter "$A/g2" --out "$P/${OUT:-cuts}" ${LIMIT:+--limit "$LIMIT"}
echo CUT_OK "$RUN"; date
