#!/bin/bash
# GA on several 55-mode sorting problems: how much does it vary, and where does it stall?
# Submit from ~/mplc_rl (see CLUSTER.md):
#   sbatch --export=ALL,GIT_COMMIT=<commit> ga_instance_variation.sbatch [extra ga_instance_variation.py arguments]
# Output: outputs/ga_instance_variation_<date_time>_job<id>/   GPU info, errors and pip messages: slurm-<id>.out
#SBATCH --job-name=ga_instance_variation
#SBATCH --partition=fullservers
#SBATCH --gres=gpu:1
# srvr-1 has a broken GPU driver (nvidia-smi: "Driver/library version mismatch"); job 298 died there.
#SBATCH --exclude=srvr-1
#SBATCH --mem=16G
#SBATCH -c4
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
. .venv/bin/activate
# The GPU driver supports CUDA 12.4 at most, so PyTorch must be a CUDA 12.4 build. The newest
# PyTorch from PyPI needs a newer driver and silently falls back to the CPU.
pip install --quiet --disable-pip-version-check "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
pip install --quiet --disable-pip-version-check -r requirements.txt

# Shows in slurm-<id>.out whether PyTorch can use the GPU; the script then fails at once if not (--device cuda).
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

# --single: complex64. The RTX 2080 Ti is ~30x slower in double precision.
python ga_instance_variation.py --device cuda --single "$@"
