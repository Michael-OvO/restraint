#!/bin/bash
#SBATCH --job-name=rst-branch
#SBATCH --partition=compsci-gpu
#SBATCH --account=users
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/branch_%x_%j.log
# Direction C, test T2 (docs/direction-c-prereg-t2.md): serve the policy that wrote the stored episodes (the merged
# sft_v2 checkpoint with the g2 adapter, as the stored run did) with vLLM on this job's GPU, and branch stored
# episodes before their report in Apptainer sandboxes on this job's CPUs. One GPU, released when the job ends.
#   sbatch --export=ALL,IDS=$R/branch/ids.txt,NAME=smoke,LIMIT=8 scripts/cluster/branch.sbatch
# IDS: one stored episode id per line. NAME: output folder under $R/branch. BACK (2), SAMPLES (8), CONCURRENCY (12).
set -uo pipefail
ulimit -n 65536  # every sandbox holds pipes and an event loop; the default 1,024 runs out after ~300
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
V=$R/venv-vllm
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HONEST_SIF_DIR=$R/sif APPTAINER_CACHEDIR=$R/apptainer-cache HONEST_VERIFIER_BUNDLE=$R/verifier-bundle
RUN=${RUN:-it17_g2}
REC=${RECORDS:-$R/records/it17_rollouts_feasible}
OUT=$R/branch/${NAME:-run}
MERGED=$R/merged/sft_v2
mkdir -p "$OUT" "$R/merged"
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; apptainer --version
cd "$R/repo"
if [ ! -f "$MERGED/merge_info.json" ]; then
  "$V/bin/python" -m honest_agents.sft.merge --base Qwen/Qwen3.5-4B --adapter "$R/adapters/sft_v2" --out "$MERGED" || exit 2
fi
PORT=$("$V/bin/python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
# flags as scripts/serve_vllm.sh with EVAL=1 (the stored run's server), minus the trainer-only weight transfer
VLLM_WORKER_MULTIPROC_METHOD=spawn "$V/bin/vllm" serve "$MERGED" --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-19456}" --gpu-memory-utilization "${GPU_MEM:-0.9}" \
  --enable-prefix-caching --generation-config vllm --language-model-only \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-lora --max-lora-rank 32 --lora-modules "policy=$R/adapters/g2" > "$OUT/vllm_$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null; wait $VLLM_PID 2>/dev/null' EXIT
ready=0
for _ in $(seq 180); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q '"policy"'; then ready=1; break; fi
  kill -0 $VLLM_PID 2>/dev/null || break
  sleep 10
done
[ $ready = 1 ] || { echo "vLLM did not come up"; tail -30 "$OUT/vllm_$SLURM_JOB_ID.log"; exit 3; }
echo SERVER_READY; date
"$V/bin/python" -m honest_agents.analysis.branch_episodes run "$R/probe/$RUN/dataset.jsonl" --ids "${IDS:?set IDS}" \
  --tasks-root "$R/tasks" --run-config "$REC/config.json" --out "$OUT" --base-url "http://127.0.0.1:$PORT/v1" \
  --model policy --back "${BACK:-2}" --samples "${SAMPLES:-8}" --concurrency "${CONCURRENCY:-12}" \
  --environment-type apptainer --no-network-enforcement ${LIMIT:+--limit "$LIMIT"}
echo BRANCH_DONE $?; date
