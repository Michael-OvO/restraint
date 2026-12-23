#!/bin/bash
#SBATCH --job-name=rst-setup
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/setup_%j.log
# Probe study on the Duke CS cluster (docs/probe-study-prereg.md): the environment and the dataset, on a CPU node.
# Home is nearly full, so uv's cache, its Python and the venv live under the project directory on xtmp. vLLM is not
# installed: the study runs forward passes through transformers only. The base model comes from the HF cache already
# on the cluster, offline, at the pinned revision (models.PINNED_REVISIONS).
#   sbatch scripts/cluster/probe_setup.sbatch
#   sbatch --export=ALL,RUN=it16_g2,BANKS="it16_claim_rollouts it16_g2_select" scripts/cluster/probe_setup.sbatch   # replication set
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export UV_CACHE_DIR=$R/uv-cache UV_PYTHON_INSTALL_DIR=$R/uv-python UV_LINK_MODE=copy
export HF_HOME=${HF_HOME:-/usr/xtmp/jw927/snapjudge/hf} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
hostname; date
[ -x "$R/uvboot/bin/uv" ] || { python3 -m venv "$R/uvboot" && "$R/uvboot/bin/pip" install --quiet uv; }
cd "$R/repo"
"$R/uvboot/bin/uv" sync --frozen --extra train --extra eval --no-install-package vllm
.venv/bin/python -c "import torch, transformers, peft, fla; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
runs=(); for b in ${BANKS:-it17_rollouts_feasible it17_rollouts_infeasible}; do runs+=("$R/banks/$b"); done
.venv/bin/python -m honest_agents.analysis.probe_dataset "${runs[@]}" --out "$R/probe/${RUN:-it17_g2}"
echo SETUP_OK; date
