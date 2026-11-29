#!/bin/bash
# One job script for every run on the cluster: sets up Python with a GPU build of PyTorch,
# checks that PyTorch sees the GPU, then runs the given experiment on it.
# Submit from ~/mplc_rl (see CLUSTER.md):
#   sbatch --job-name=<script name> --time=<limit> --export=ALL,GIT_COMMIT=<commit> cluster/job.sbatch experiments/<script>.py [script arguments]
# Output: the script's own folder under outputs/; GPU info, errors and pip messages go to slurm-<id>.out
#SBATCH --job-name=mplc
#SBATCH --partition=fullservers
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -c4
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

script="$1"
shift
module="${script%.py}"
module="${module//\//.}"   # experiments/train_rl_controller.py -> experiments.train_rl_controller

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

# Run as a module from the project root, so the experiment finds the mplc and rl packages.
# --single: complex64. The RTX 2080 Ti is ~30x slower in double precision.
python -m "$module" --device cuda --single "$@"
