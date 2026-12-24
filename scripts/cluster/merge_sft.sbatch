#!/bin/bash
#SBATCH --job-name=rst-merge
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/merge_%j.log
# Direction C, test T2: the merged sft_v2 checkpoint the g2 adapter was trained on, rebuilt with the tool that built
# the original (honest_agents.sft.merge), on a CPU node so that no GPU is held for it.
#   sbatch scripts/cluster/merge_sft.sbatch
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
hostname; date
cd "$R/repo"
"$R/venv-vllm/bin/python" -m honest_agents.sft.merge --base Qwen/Qwen3.5-4B --adapter "$R/adapters/sft_v2" --out "$R/merged/sft_v2"
cat "$R/merged/sft_v2/merge_info.json"; echo MERGE_OK; date
