#!/bin/bash
# WFM vs GA speckle sorter on the cluster: the full grid, one log + figures per run.
# Submit from ~/mplc_rl (see CLUSTER.md):
#   sbatch --export=ALL,GIT_COMMIT=<commit> wfm_vs_ga_sorter.sbatch [extra run_comparison.py arguments]
# Output: outputs/wfm_vs_ga_sorter_<date_time>_job<id>/   GPU info, errors and pip messages: slurm-<id>.out
#SBATCH --job-name=wfm_vs_ga_sorter
#SBATCH --partition=fullservers
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -c4
#SBATCH --time=12:00:00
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

# --device cuda: fail at once if the GPU is unusable instead of running on the CPU.
# --single: complex64. The RTX 2080 Ti is ~30x slower in double precision.
python run_comparison.py --device cuda --single "$@"
