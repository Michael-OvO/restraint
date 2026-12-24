#!/bin/bash
#SBATCH --job-name=rst-vllm-setup
#SBATCH --partition=compsci
#SBATCH --account=users
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/usr/xtmp/jw927/restraint/logs/vllm_setup_%j.log
# Direction C, test T2: a second environment with vLLM (the locked 0.30.0), for sampling continuations. It is a
# separate folder ($R/venv-vllm) so the probe study's environment ($R/repo/.venv, built without vLLM) stays as is.
#   sbatch scripts/cluster/vllm_setup.sbatch
set -euo pipefail
R=${RESTRAINT_ROOT:-/usr/xtmp/jw927/restraint}
export UV_CACHE_DIR=$R/uv-cache UV_PYTHON_INSTALL_DIR=$R/uv-python UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT=$R/venv-vllm
hostname; date
cd "$R/repo"
"$R/uvboot/bin/uv" sync --frozen --extra train --extra eval
"$R/venv-vllm/bin/python" -c "import torch, vllm, transformers; print('torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__)"
echo VLLM_SETUP_OK; date
