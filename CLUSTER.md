# Running code on the university GPU cluster (private repo only: contains host and username, never make the repo public)

The user wants running code on the cluster to be as automatic as possible:
when they say "run X on the cluster", do the full loop below without asking
for each step, then report results.

## Connection
- Host: `132.66.53.160` (login node hostname `srvr-mgmt`), user `eprojuser005`
- **The TAU VPN must be connected** for any ssh/scp (upload, submit, status, download). Without it,
  ssh fails with "Connection timed out". A running job does not need the VPN.
- Auth: SSH key `~\.ssh\id_ed25519` is installed on the server — no password needed.
  Always use `ssh -o BatchMode=yes ...` so a broken key fails fast instead of hanging on a prompt.
  Both of the user's PCs have their own key set up. The private key never leaves its PC.
- Setting up a new PC (the user does this; it needs the cluster password, which Claude must not type):
  1. `ssh-keygen -t ed25519`, Enter at every prompt (no passphrase, so jobs can run unattended).
  2. With the VPN on: `type "$env:USERPROFILE\.ssh\id_ed25519.pub" | ssh eprojuser005@132.66.53.160 "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"`
     The first time it asks to trust the host: `yes`. Then the cluster password. No output means success.
  3. Test: `ssh -o BatchMode=yes eprojuser005@132.66.53.160 hostname` must print `srvr-mgmt...` with no prompt.
  "Permission denied (publickey,...)" means the key is not on the server yet; repeat step 2.
- Local PC is Windows; use the built-in `ssh` / `scp` from **PowerShell**. Git Bash has its own ssh,
  which fails here with "Host key verification failed".
- Remote project dir: `~/mplc_rl` (this project only). `~/myproject` belongs to something else: never touch it.
  `~/mplc_rl` holds the uploaded code, `data/`, its own `.venv` (created by the job script), `outputs/`
  and the `slurm-<jobid>.out` files.

## Hard rules
- The SSH host is a shared **login node**. Never run Python, training or GPU work on it directly.
  Only light commands there: `scp`, `ls`, `cat`, `mkdir`, `sbatch`, `squeue`, `sacct`, `scancel`, `sinfo`.
- All heavy work goes through Slurm (`sbatch` for jobs, `srun` for short interactive commands).
- Never use an IDE "remote interpreter" on this host.
- Scripts are unattended: everything is saved to files under `outputs/`, never `plt.show()`.
  Our scripts print nothing; only errors and pip messages land in `slurm-<jobid>.out`.

## Slurm cheat sheet
- `--gres=gpu:1` (only if a GPU is needed), `--mem`, `-c4`, `--time` (the job is killed at the limit)
- Partition: `fullservers` (nodes srvr-1..3; check `sinfo` if jobs stay pending)
- `squeue -u eprojuser005` — ST: PD pending, R running; gone from list = finished
- `sacct -j <id> --format=JobID,State,ExitCode,Elapsed` — final state after finishing
- `scancel <id>` — cancel

## GPU and PyTorch
- The 2080 Ti nodes (11 GB, driver 550 = CUDA 12.4 at most) are srvr-2 and srvr-3; check `sinfo -N -o '%N %t %G'`.
- As of 2026-11-22: srvr-3 was down, and **srvr-1 (an RTX 5000 Ada) has a broken GPU driver** (`nvidia-smi`: "Driver/library version mismatch", kernel module 595.71.05 vs library 595.84; only an admin can fix it, by a reboot). A job landing there dies in seconds (job 298), so `ga_instance_variation.sbatch` has `#SBATCH --exclude=srvr-1`. That leaves only srvr-2, shared with other users, so jobs can wait a long time `PENDING (Resources)`. See who holds it with `squeue -p fullservers -o '%i %u %T %M %R'`. Re-check srvr-1 with a short `srun -w srvr-1 --gres=gpu:1 -t 2 nvidia-smi -L` before dropping the exclude.
- PyTorch must be a CUDA 12.4 build (`torch==2.6.0` from `https://download.pytorch.org/whl/cu124`).
  The newest PyTorch from PyPI needs a newer driver and silently falls back to the CPU (job 287 ran
  on the CPU this way and was cancelled).
- Job scripts run with `--device cuda`, so a missing GPU fails at once instead of running on the CPU.
- The 2080 Ti is ~30x slower in double precision, so runs use `--single` (complex64).

## Job scripts
- `wfm_vs_ga_sorter.sbatch`: the WFM vs GA grid. It prints the GPU into `slurm-<jobid>.out`, creates
  `.venv` if missing, installs the CUDA 12.4 PyTorch and `requirements.txt` (quick when already
  installed), then runs `run_comparison.py --device cuda --single` with any extra arguments.
- Results: `outputs/wfm_vs_ga_sorter_<date_time>_job<jobid>/` with `run.log`, the `.pt` files and the figures.
  The folder name contains the job ID, so `jobs.log` is enough to find it.
- `ga_instance_variation.sbatch`: same setup (venv, CUDA 12.4 PyTorch, `--device cuda --single`), plus a line that
  prints `torch ... cuda available: ...` into `slurm-<jobid>.out`; runs `ga_instance_variation.py`.
  Results: `outputs/ga_instance_variation_<date_time>_job<jobid>/`. Upload `ga_instance_variation.py` and the `.sbatch`
  together with the usual files (`scp -r mplc run_comparison.py make_figures.py ga_instance_variation.py requirements.txt <script>.sbatch`;
  `ga_instance_variation.py` imports helpers from `run_comparison.py`).
- Check a running job is on the GPU: `slurm-<jobid>.out` shows `cuda available: True` and the `device` line of `run.log` names the GPU.
- Windows line endings break the `.sbatch` on the cluster; run `sed -i 's/\r$//' <script>.sbatch` there after uploading.

## The workflow (VPN on; run from the local project root)
Let `H = eprojuser005@132.66.53.160`.
1. Upload the code (every time):
   `ssh -o BatchMode=yes H "mkdir -p mplc_rl/data"`
   `scp -r mplc run_comparison.py make_figures.py requirements.txt wfm_vs_ga_sorter.sbatch H:~/mplc_rl/`
   First time only (or if missing on the cluster), the data:
   `scp data\Speckle_sorter_bases.mat H:~/mplc_rl/data/`
2. Submit, passing the local commit (the cluster copy has no git). Commit local changes first, so the
   commit really matches the uploaded code:
   `ssh -o BatchMode=yes H "cd mplc_rl && sbatch --export=ALL,GIT_COMMIT=<git rev-parse --short HEAD> wfm_vs_ga_sorter.sbatch"`
   → note the job ID.
3. Log it: append a line to `jobs.log` in the local project root:
   `<date time> | <jobid> | <script> | <short description>`
   (so a later session can find the job after the PC was off).
4. Poll `squeue` about every minute (longer for long jobs) until the job is gone, then check `sacct`.
5. Download into the local project:
   `scp -r "H:~/mplc_rl/outputs/*_job<jobid>" .\outputs\`
   `scp H:~/mplc_rl/slurm-<jobid>.out .\outputs\<the run folder just downloaded>\`
6. Read `run.log` and the figures and summarize the results for the user. If it failed, read
   `slurm-<jobid>.out`, fix the problem, and resubmit (repeat from step 1). For bigger problems
   (wrong approach, no GPU, repeated failures) stop and ask.

## Resuming in a new session
If the user asks "did my job finish?": read `jobs.log` for the latest job ID(s); if missing, use
`squeue -u eprojuser005` and `sacct -u eprojuser005 --starttime <date>`. Then continue from step 4.
