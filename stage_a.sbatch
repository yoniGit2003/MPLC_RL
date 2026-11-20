#!/bin/bash
# Stage A on the cluster: WFM and GA over the full grid, one log + figures per run.
# Submit from ~/mplc_rl (see CLUSTER.md):
#   sbatch --export=ALL,GIT_COMMIT=<commit> stage_a.sbatch [extra run_comparison.py arguments]
# Output: outputs/stage_a/<date_time>_job<id>/   Errors and pip messages: slurm-<id>.out
#SBATCH --job-name=stage_a
#SBATCH --partition=fullservers
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -c4
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
. .venv/bin/activate
pip install --quiet --disable-pip-version-check -r requirements.txt

python run_comparison.py "$@"
