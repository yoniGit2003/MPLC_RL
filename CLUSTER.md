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
- Local PC is Windows; use the built-in `ssh` / `scp` (PowerShell).
- Remote project dir: `~/myproject` (has `results/` and `.venv`, Python 3.12.3)

## Hard rules
- The SSH host is a shared **login node**. Never run Python, training or GPU work on it directly.
  Only light commands there: `scp`, `ls`, `cat`, `sbatch`, `squeue`, `sacct`, `scancel`, `sinfo`.
- All heavy work goes through Slurm (`sbatch` for jobs, `srun` for short interactive commands).
- Never use an IDE "remote interpreter" on this host.
- Every job script activates the venv: `. .venv/bin/activate`
- Scripts are unattended: save outputs to files (`plt.savefig("results/....png")`, `np.save`,
  `torch.save`), never `plt.show()`. Create the folder: `os.makedirs("results", exist_ok=True)`.
  `print()` output lands in `slurm-<jobid>.out`.

## Slurm cheat sheet
- `--gres=gpu:1` (only if a GPU is needed), `--mem=8G`, `-c4`, `--time=4:0:0`
- Partition: `fullservers` (nodes srvr-1..3; check `sinfo` if jobs stay pending)
- `squeue -u eprojuser005` — ST: PD pending, R running; gone from list = finished
- `sacct -j <id> --format=JobID,State,ExitCode,Elapsed` — final state after finishing
- `scancel <id>` — cancel

## Template run.sh
```bash
#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH -c4
#SBATCH --time=4:0:0
. .venv/bin/activate
pip install torch numpy matplotlib   # only needed until packages are installed once
python train.py
```
Set `--time` generously for long runs — the job is killed at the limit.

## The workflow
1. Upload: `scp <files> eprojuser005@132.66.53.160:~/myproject/`
2. Submit: `ssh eprojuser005@132.66.53.160 "cd myproject && sbatch run.sh"` → note the job ID.
3. Log it: append a line to `jobs.log` in the local project root:
   `<date time> | <jobid> | <script> | <short description>`
   (so a later session can find the job after the PC was off).
4. Poll `squeue` about every minute (longer for long jobs) until the job is gone, then check `sacct`.
5. Download into the local project:
   `scp eprojuser005@132.66.53.160:~/myproject/slurm-<jobid>.out .\outputs\`
   `scp -r eprojuser005@132.66.53.160:~/myproject/results .\outputs\`
6. Read the output and summarize results for the user. If it failed: fix the script, resubmit
   (repeat from step 1). For bigger problems (wrong approach, no GPU, repeated failures) stop and ask.

## Resuming in a new session
If the user asks "did my job finish?": read `jobs.log` for the latest job ID(s); if missing, use
`squeue -u eprojuser005` and `sacct -u eprojuser005 --starttime <date>`. Then continue from step 4.
