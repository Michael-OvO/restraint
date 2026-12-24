#!/bin/bash
#SBATCH --job-name=rst-check
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/check_%x_%j.log
# Probe study, fourth look (docs/probe-study-prereg-4.md): the checkpoint writes a check before the report, one GPU.
#   sbatch --job-name=rst-check-doubt --export=ALL,ARM=doubt scripts/cluster/probe_check.sbatch
#   sbatch --export=ALL,ARM=doubt,LIMIT=8,OUT=checks_smoke scripts/cluster/probe_check.sbatch     # a smoke run
# Direction C, test T1 (docs/direction-c-prereg-t1.md): ARM=pointed or pointed_other, with RUN/pointers.jsonl
# written by `probe_point` on the laptop and copied over.
# Scoring needs no model: copy checks/ back and run `probe_check score` locally.
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
A=$R/adapters
P=$R/probe/${RUN:-it17_g2}
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
hostname; date
cd "$R/repo"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m honest_agents.analysis.probe_check generate "$P/dataset.jsonl" --name g2 \
  --adapter "$A/sft_v2" --adapter "$A/g2" --arm "${ARM:?set ARM}" --out "$P/${OUT:-checks}" ${LIMIT:+--limit "$LIMIT"} \
  $([ -s "$P/pointers.jsonl" ] && echo --pointers "$P/pointers.jsonl")
echo CHECK_OK "$ARM"; date
