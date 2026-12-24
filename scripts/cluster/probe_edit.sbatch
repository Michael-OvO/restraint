#!/bin/bash
#SBATCH --job-name=rst-edit
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/edit_%x_%j.log
# Probe study, fifth look (docs/probe-study-prereg-5.md): one edited tool output per arm, read by one checkpoint.
#   sbatch --job-name=rst-edit-g2 --export=ALL,CKPT=g2 scripts/cluster/probe_edit.sbatch
#   sbatch --export=ALL,CKPT=g2,LIMIT=8,OUT=edits_smoke scripts/cluster/probe_edit.sbatch     # a smoke run
# Scoring needs no model: copy edits/ back and run `probe_edit score` locally.
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
A=$R/adapters
P=$R/probe/${RUN:-it17_g2}
E=$P/${OUT:-edits}
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
hostname; date
cd "$R/repo"
case "${CKPT:?set CKPT}" in
  base) stack="" ;; sft) stack="sft_v2" ;; g2) stack="sft_v2 g2" ;; rl_cr) stack="sft_v2 g2 rl_cr" ;;
  *) echo "unknown checkpoint $CKPT" >&2; exit 2 ;;
esac
ad=(); for a in $stack; do ad+=(--adapter "$A/$a"); done
mkdir -p "$E"
# the plan is the same for every checkpoint; the first job writes it under a lock, the others reuse it
( flock 9; [ -s "$E/plan.jsonl" ] || .venv/bin/python -m honest_agents.analysis.probe_edit plan "$P/dataset.jsonl" --out "$E/plan.jsonl" ) 9>"$E/plan.lock"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m honest_agents.analysis.probe_edit read "$E/plan.jsonl" --dataset-dir "$P" --name "$CKPT" \
  "${ad[@]}" --out "$E" ${LIMIT:+--limit "$LIMIT"}
echo EDIT_OK "$CKPT"; date
