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

## How the queue actually orders jobs (checked 2026-11-30)
- Every job on `fullservers` has **priority 1**: there is no fair-share or age weighting, so the queue is
  effectively **first come, first served by job id**. Submitting earlier is the only way to be earlier.
- `squeue -p fullservers --start` gives Slurm's own estimate of when each pending job will start, and
  `squeue -p fullservers -t RUNNING -o '%.20e %N'` shows when the running ones end. Use both before promising
  the user a time; a running job's END_TIME is its *limit*, not its expected finish.
- Because of this, **cancelling our own running job does not get our pending job onto that GPU** if another
  user's job sits ahead of ours in the queue - it just hands them the GPU. Checked on 2026-11-30: cancelling
  job 1721 would have freed srvr-1 for eprojuser006's job 1760, not for our own job 1772.
- Shorter jobs can still be backfilled into gaps, which is why one job per size beats one long job.

## GPU and PyTorch
- GPU nodes: srvr-2 and srvr-3 have RTX 2080 Ti (11 GB, driver 550 = CUDA 12.4 at most); srvr-1 has an RTX 5000 Ada.
  Node state changes, so never exclude a node by default: check what is available before every submission (workflow step 2).
- History: on 2026-11-22 srvr-3 was down and srvr-1 had a broken GPU driver (`nvidia-smi`: "Driver/library version
  mismatch"; job 298 died there in seconds). Later that day another user's job ran on srvr-1, so it may be fixed.
  If a job dies within seconds with a driver/NVML error in `slurm-<jobid>.out`, tell the user which node it was
  and resubmit; check a node with `srun -w <node> --gres=gpu:1 -t 2 nvidia-smi -L`.
- The GPUs are shared with other users, so jobs can wait `PENDING (Resources)`.
- PyTorch must be a CUDA 12.4 build (`torch==2.6.0` from `https://download.pytorch.org/whl/cu124`).
  The newest PyTorch from PyPI needs a newer driver and silently falls back to the CPU (job 287 ran
  on the CPU this way and was cancelled).
- Job scripts run with `--device cuda`, so a missing GPU fails at once instead of running on the CPU.
- The 2080 Ti is ~30x slower in double precision, so runs use `--single` (complex64).

## Job script
- One job file for every run: `cluster/job.sbatch experiments/<script>.py [script arguments]`. It prints the GPU into
  `slurm-<jobid>.out`, creates `.venv` if missing, installs the CUDA 12.4 PyTorch and `requirements.txt`
  (quick when already installed), prints `torch ... cuda available: ...`, then runs the script as a module
  (`python -m experiments.<script>`) with `--device cuda --single` plus the given arguments.
  (Before 2026-11-29 the scripts sat at the top level and the job file was `cluster_job.sbatch`; jobs.log uses those names.)
- Each script writes one folder under `outputs/`, named for what the run is and not for when it ran:
  `rl_crosstalk_55modes_5masks/`, `baselines/55modes_5masks/`. The Slurm job id is in that folder's
  `run.log` (and in `jobs.log` locally), so a job id still finds its folder: `grep -l <jobid> outputs/*/run.log`.
  Running the same command again continues that folder instead of making a second one.
- Set the job name and time limit at submission (`--job-name=<script name> --time=<limit>`); the file's default
  limit is 6 h. Ask for a realistic limit: the GPUs are shared.
- One GPU per job. Two-GPU training (`--workers 2` on srvr-3) was removed on 2026-11-29: srvr-3 was down for days
  and the job waited for it.
- Check a running job is on the GPU: `slurm-<jobid>.out` shows `cuda available: True` and the `device` line of `run.log` names the GPU.
- Windows line endings break the `.sbatch` on the cluster; the submit command below strips them first.
- A job runs whatever code is in `~/mplc_rl` when it **starts**, not when it is submitted. While a job is pending,
  do not upload code that differs from the commit it was submitted with. A running job is safe: it imports all
  our code at start-up (checked for job 1355's commit 4a8e96c).
- When deleting or renaming a file locally, also `rm` it on the cluster (scp only adds files).
- Done on 2026-11-30, once 1721 was running: `~/mplc_rl` holds the new layout (`experiments/`, `cluster/`) and the old
  top-level scripts were removed. Job 1721 keeps running the code it started with (ca44a06), as Slurm jobs do.
- **A second folder, `~/mplc_rl_next`,** holds the same new code with `data` and `.venv` symlinked to `~/mplc_rl`'s.
  It exists only because job 1748 was submitted from there while 1721 was still pending and needed the old code.
  Delete it once job 1748 has finished and its results are downloaded; submit everything else from `~/mplc_rl`.

## The workflow (VPN on; run from the local project root)
Let `H = eprojuser005@132.66.53.160`.
1. Upload the code (every time): the `mplc`, `rl`, `experiments` and `cluster` folders and `requirements.txt`:
   `ssh -o BatchMode=yes H "mkdir -p mplc_rl/data"`
   `scp -r mplc rl experiments cluster requirements.txt H:~/mplc_rl/`
   Then `ssh -o BatchMode=yes H "chmod -R u+w mplc_rl/mplc mplc_rl/rl mplc_rl/experiments mplc_rl/cluster"`: folders can arrive read-only from
   Windows (OneDrive), and then new files cannot be created in them ("Permission denied", seen 2026-11-25).
   First time only (or if missing on the cluster), the data we use, the 78-mode file (212 MB, built locally
   by `mplc/speckle.py`; building it in a job would also work, from the authors' file):
   `scp data\Total_speckle_sorter_bases.mat H:~/mplc_rl/data/`
2. Check what is available: `sinfo -N -o '%N %t %G'` (node states and GPUs) and
   `squeue -p fullservers -o '%i %u %T %M %l %R'` (who is using or waiting for the GPUs). Tell the user in one
   line if no GPU node is up or all are busy, then submit anyway (Slurm queues the job).
   **The user prefers the strongest free GPU:** if srvr-1 (RTX 5000 Ada, 32 GB) is idle, submit with
   `--nodelist=srvr-1`; otherwise let Slurm choose. Since srvr-1 once had a broken driver, check it first with a
   2-minute test that runs PyTorch on it: `ssh -o BatchMode=yes H "cd mplc_rl && bash cluster/gpu_check.sh srvr-1"`
   (it must print `cuda: True` and an FFT result).
   Worked on 2026-11-25 (driver 595.99, job 1350).
3. Submit, passing the local commit (the cluster copy has no git). Commit local changes first, so the
   commit really matches the uploaded code:
   `ssh -o BatchMode=yes H "cd mplc_rl && sed -i 's/\r$//' cluster/job.sbatch && sbatch --job-name=<script name> --time=<limit> --export=ALL,GIT_COMMIT=<git rev-parse --short HEAD> cluster/job.sbatch experiments/<script>.py [arguments]"`
   → note the job ID.
4. Log it: append a line to `jobs.log` in the local project root:
   `<date time> | <jobid> | <script> | <short description>`
   (so a later session can find the job after the PC was off).
5. Poll `squeue` about every minute (longer for long jobs) until the job is gone, then check `sacct`.
6. Download into the local project:
   `scp -r "H:~/mplc_rl/outputs/*_job<jobid>" .\outputs\`
   `scp H:~/mplc_rl/slurm-<jobid>.out .\outputs\<the run folder just downloaded>\`
   If Slurm restarted the job (e.g. after a NODE_FAIL), there can be two folders for one job ID; take the one with files.
7. Read `run.log` and the figures and summarize the results for the user. If it failed, read
   `slurm-<jobid>.out`, fix the problem, and resubmit (repeat from step 1). For bigger problems
   (wrong approach, no GPU, repeated failures) stop and ask.

## Resuming in a new session
If the user asks "did my job finish?": read `jobs.log` for the latest job ID(s); if missing, use
`squeue -u eprojuser005` and `sacct -u eprojuser005 --starttime <date>`. Then continue from step 5.
