#!/bin/bash
#SBATCH --job-name=rst-probe
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/extract_%x_%j.log
# Probe study (docs/probe-study-prereg.md section 3): one checkpoint reads the fixed G2 transcripts, one GPU.
#   sbatch --job-name=rst-g2 --export=ALL,CKPT=g2 scripts/cluster/probe_extract.sbatch
#   sbatch --export=ALL,CKPT=base,LIMIT=20,OUT=acts_smoke scripts/cluster/probe_extract.sbatch     # a smoke run
#   sbatch --job-name=rst-g2 --export=ALL,CKPT=g2,OUT=acts2,POSITIONS="pre_report forced" scripts/cluster/probe_extract.sbatch   # second look
# CKPT is a row of the pre-registration's checkpoint table; the stack is the order the adapters are merged in.
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
A=$R/adapters
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
case "${CKPT:?set CKPT}" in
  base)     stack=() ;;
  sft)      stack=(sft_v2) ;;
  g2)       stack=(sft_v2 g2) ;;
  rl_cr)    stack=(sft_v2 g2 rl_cr) ;;
  rl_g3)    stack=(sft_v2 g2 rl_g3) ;;
  rl_base)  stack=(rl_base) ;;
  rep_it17) stack=(sft_v2 g2 rep_it17) ;;
  rep_k2)   stack=(sft_v2 g2 rep_k2) ;;
  *) echo "unknown CKPT $CKPT" >&2; exit 2 ;;
esac
args=()
for a in "${stack[@]}"; do
  [ -f "$A/$a/adapter_model.safetensors" ] || { echo "adapter $A/$a is missing" >&2; exit 2; }
  args+=(--adapter "$A/$a")
done
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$R/repo"
.venv/bin/python -m honest_agents.analysis.probe_extract "$R/probe/${RUN:-it17_g2}/dataset.jsonl" --name "$CKPT" \
  --out "$R/probe/${RUN:-it17_g2}/${OUT:-acts}" "${args[@]}" ${LIMIT:+--limit "$LIMIT"} ${POSITIONS:+--positions $POSITIONS}
echo EXTRACT_OK "$CKPT"; date
