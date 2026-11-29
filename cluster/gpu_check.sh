#!/bin/bash
# Two-minute check that a GPU node works with our PyTorch, before submitting a long job to it.
# Run from ~/mplc_rl on the cluster (needs the .venv that cluster/job.sbatch creates):
#   bash cluster/gpu_check.sh srvr-1
# Prints the GPU and driver, "cuda: True" and one FFT result; anything else means: do not use that node.
timeout 150 srun -p fullservers -w "$1" --gres=gpu:1 -t 2 bash -c '
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cd ~/mplc_rl && . .venv/bin/activate
python - <<PY
import torch
print(torch.__version__, "cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
x = torch.randn(512, 512, device="cuda", dtype=torch.complex64)
print("fft ok", torch.fft.fft2(x).abs().mean().item())
PY
'
