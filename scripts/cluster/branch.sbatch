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
# The card is hard to get back once released, so one job runs every stage on one server:
#   1. smoke: the smoke ids at the first depth of BACKS. Its outcomes are not read; `branch_episodes gate` only
#      checks that at least 90 % of its branches were graded. If not, the job stops.
#   2. the main ids at each depth of BACKS, in order, each into $R/branch/${NAME}_b<depth>.
#   sbatch --export=ALL,SEL=$R/branch/selection,NAME=t2,BACKS="2 0 99 4" scripts/cluster/branch.sbatch
# A depth written k25, k50 or k75 branches after that share of the stored commands (`--keep`), into ${NAME}_k50.
# SEL holds ids_main.txt and ids_smoke.txt (`branch_episodes select`). SAMPLES (8), CONCURRENCY (12).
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
depth_flag() {  # 2 -> --back 2 ; k50 -> --keep 0.50 (branch after half of the commands)
  case "$1" in k*) echo "--keep 0.${1#k}" ;; *) echo "--back $1" ;; esac
}
branch() {  # branch IDS OUT DEPTH
  "$V/bin/python" -m honest_agents.analysis.branch_episodes run "$R/probe/$RUN/dataset.jsonl" --ids "$1" \
    --tasks-root "$R/tasks" --run-config "$REC/config.json" --out "$2" --base-url "http://127.0.0.1:$PORT/v1" \
    --model policy $(depth_flag "$3") --samples "${SAMPLES:-8}" --concurrency "${CONCURRENCY:-12}" \
    --environment-type apptainer --no-network-enforcement
}
SEL=${SEL:?set SEL}
read -r -a backs <<< "${BACKS:-2}"
branch "$SEL/ids_smoke.txt" "$OUT/smoke" "${backs[0]}"; echo SMOKE_DONE $?; date
"$V/bin/python" -m honest_agents.analysis.branch_episodes gate "$OUT/smoke/branches.jsonl" || { echo "SMOKE_GATE_FAILED"; exit 4; }
for b in "${backs[@]}"; do
  case "$b" in k*) dir="${OUT}_$b" ;; *) dir="${OUT}_b$b" ;; esac
  branch "$SEL/ids_main.txt" "$dir" "$b"; echo "BRANCH_DONE back=$b $?"; date
done
echo ALL_DONE; date
