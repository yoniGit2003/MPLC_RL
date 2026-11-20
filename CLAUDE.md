# MPLC_RL: RL-bootstrapped gradient optimisation of Multi-Plane Light Converters

Research project (TAU, started Nov 2026). Repo: https://github.com/yoniGit2003/MPLC_RL
Work happens on two PCs, with the folder in OneDrive. See "Working across two PCs" below.

## What the project is
- **MPLC:** M phase masks separated by free-space propagation. It implements a transformation on d spatial modes.
- **Regime:** few planes, many modes (d >> M, e.g. d=55, M=5, 700x700 px, lambda=633 nm, dz=50 mm, 12.5 um pitch). The objective landscape is non-convex.
- **Base algorithm (do not replace, build on it):** adjoint gradient-ascent (GA) inverse design from Kupianskyi, Horsley, Phillips, APL Photonics 8, 026101 (2023), arXiv:2209.11081.
  - Objective: F(theta) = alpha*sum|<t_n,u_n>|^2 - beta*sum_{n'!=n}|<t_n',u_n>|^2 (a gamma background-power term in the circuit variant).
  - Update: theta <- theta + eta*sign(dF/dtheta), all pixels at once. Gradients come from one forward and one backward pass (adjoint method).
  - Published anchors: d=55, M=5 sorter has crosstalk C_r ~0.02 (GA) vs ~0.18 (WFM). A 28x28 random circuit has fidelity f_M ~0.96 (GA) vs ~0.58 (WFM).
  - Upstream reference code: https://github.com/structuredlightlab/gradient_ascent_phase_mask_design.git
- **Our idea:** wrap GA in an RL controller. GA does the heavy lifting, and the agent makes the global decisions a first-order local method can't.
  - **Observes:** a compact summary of the optimiser state, independent of P and d. It includes objective terms and their changes, coupling-matrix statistics, per-plane gradient norms, sign-agreement between iterations (a plateau indicator), t/T_max, and the current hyperparameters.
  - **Acts** once per macro-step of K GA iterations (K~25, T_max=1500, so ~60 decisions per episode):
    1. step-size multiplier c_eta in [0.5, 2]
    2. objective re-weighting (alpha, beta or gamma)
    3. per-mode focus knob kappa in [0, 3], with w_n ∝ (1-f_n)^kappa
    4. perturbation trigger: none, smoothed random phase kick on the worst-gradient plane, partial WFM sweep, or revert to best-so-far
  - **Reward:** dense reward r_t = improvement of the primary metric per macro-step, plus a terminal bonus against a fixed-budget vanilla-GA run on the same instance. Positive return means beating published GA at equal compute.
  - **Training:** PPO with a small MLP policy (~1e5 params). SAC is the fallback. Curriculum: d 25->55, M 3-5.
  - **Simulator:** differentiable PyTorch angular-spectrum propagation on GPU. GA inner steps and RL rollouts share one code path.

## Work plan (from context/main.pdf)
- **Stage A: baseline reproduction. This gates all RL work.**
  1. Differentiable MPLC simulator (exact base-paper config).
  2. Re-implement WFM and GA and reproduce the anchor numbers within ±20%.
  3. Log optimisation traces (20 seeds per task) to characterise stagnation and fix T_max.
- **Stage B: RL controller.**
  1. Gym-style env wrapping the GA loop. Scripted constant actions must recover vanilla GA exactly.
  2. Hand-designed heuristic controller (rule-based annealing plus kick-on-plateau) as an intermediate baseline.
  3. Train PPO per task family, with ablations by action group (step-size only / weights only / kicks only / full).
- **Stage C: evaluation.**
  - Tasks: T1 random speckle sorter (d=55, M=5); T2 random 28x28 circuit (M=5, phase-fixed objective); T3 OAM sorter (d=31, M=3); T4 generalisation to held-out d in {40, 70} and M in {3, 4}.
  - Metrics:
    - Primary: total crosstalk C_r (sorters) and matrix fidelity f_M (circuits).
    - Secondary: mean efficiency, worst-mode fidelity, and iterations to C_r <= 0.05.
  - All comparisons at equal forward/backward-pass budget.
  - Stats: N_s=30 seeds, paired design, median and IQR, Wilcoxon signed-rank at p<0.01 with Holm correction.
  - Success criteria:
    - C1: >=25% C_r reduction vs tuned GA on T1-T3.
    - C2: RL-GA >= heuristic controller.
    - C3: >=40% faster to equal quality (alternative to C1).
    - C4: zero-shot keeps >=70% of the in-distribution gain.
    - C5: the gain survives hardware imperfections (±1 px misalignment, 8-bit phase quantisation).
- **Risks:** reward hacking (audit on held-out instances), RL sample cost (reduced 350x350 grids for training), baseline non-reproducibility (Stage A gate).

## Current status (UPDATE THIS at the end of each work session)
- Last updated: 2026-11-20 (evening, after Stage A run)
- Stage A has run on the cluster (job 289, 36/36 designs, 1h14m, results in `outputs/wfm_vs_ga_sorter/` (renamed by the user from `wfm_vs_ga_sorter_2026-11-20_1653_job289`); only its `run.log` and figures are in git, the `.pt` files with the masks are local and in OneDrive).
  - N=55, M=5: GA crosstalk 2.09% (paper ~2%, matches), WFM 13.3% (paper ~18%, 26% lower, outside the +-20% gate); WFM/GA ratio 6.4x vs ~9x. M=3 curves and all trends match the paper. 5 planes beat 3 planes for both methods.
  - Open question: our own WFM implementation looks stronger than the paper's. Check it before the RL work.
  - Padded evaluation (log numbers) is worse than the unpadded trace (GA N=55 M=5: 2.09% vs ~0.8%).
  - GA is a faithful port of the authors' notebook. WFM is our own implementation (it isn't in their repo).
  - The run: WFM and GA for N in {3,6,10,15,21,28,36,45,55} x M in {3,5}, 700 px, up to 1000 iterations (GA stops early), single precision (complex64) on the cluster GPU. One cluster job (`wfm_vs_ga_sorter.sbatch`), no smoke jobs.
  - Job 287 ran on the CPU by mistake (PyTorch too new for the driver) and was cancelled after 4 designs; its folder `2026-11-20_1602_job287` on the cluster is not the real run.
- Data: `data/Speckle_sorter_bases.mat` (158 MB, gitignored) comes from the authors' repo. It is downloaded automatically on first use (`ensure_data` in `mplc/sorter.py`); the authors' repo has no license, so never publish it.
- Both PCs can reach the cluster (own SSH key each, TAU VPN required).
- Next: decide whether the WFM gap matters (see open question), then continue Stage A step 3 (traces over seeds) once seeds exist.

## Code layout
- `mplc/optics.py`: SystemConfig, angular-spectrum propagation, and the `MPLC` class (forward/backward passes, Fourier lens to the output plane). It counts "propagations" (all modes across one gap or the lens), the compute unit for comparing methods (later also GA+RL).
- `mplc/sorter.py`: the sorter task and how it is scored.
  - Data: `ensure_data` downloads the speckle bases into `data/` if missing; `load_speckle_sorter` loads them into a `SorterTask`.
  - Metrics: crosstalk, efficiency and localised fidelity. `evaluate_padded` is the final evaluation without FFT wrap-around.
  - `History`: the optimisation trace.
- `mplc/algorithms.py`: the two design methods, gradient ascent (`run_ga`, `GAConfig`) and wavefront matching (`run_wfm`, `WFMConfig`).
- `run_comparison.py`: runs both methods over a grid of N and M and writes `outputs/wfm_vs_ga_sorter_<date_time>[_job<id>]/` (one folder holds the log, `.pt` files and figures).
  - `run.log`: every number, with a fixed structure written only by code: [run], [definitions], [system], configs, [results] (one row per design, columns ready for GA+RL rows later), [per_mode] and [trace ...] for the largest design, [files]. It contains our results only, never the paper's. Nothing is printed to the console.
  - One `.pt` per design (plain dicts, `torch.load(weights_only=True)`).
- `make_figures.py`: builds `crosstalk_vs_modes.png`, `mode_gallery.png`, `crosstalk_matrix.png`, `convergence.png` from a run folder. The paper's Fig. 2 crosstalk values (read by eye, approximate) live only here.
- `wfm_vs_ga_sorter.sbatch`: the Slurm job for that grid (see `CLUSTER.md`).
- Known notebook-vs-paper differences:
  - The notebook defaults to 3 planes, while the paper anchor uses 5.
  - The notebook updates masks one at a time (sequential), not all at once.

## Context files (`context/`)
- `main.pdf`: the 4-page research project plan (source of truth for the plan above).
- `2209.11081v1.pdf`: the Kupianskyi et al. GA paper.
- `MPLC_Conversation.pdf`: a chaptered explanation of the proposal, with RL and PPO explained from scratch.
- `gradient_ascent_phase_mask_design_link.txt`: link to the authors' code.

## Working across two PCs
- The repo is in OneDrive and is also a git repo. Treat GitHub as the source of truth.
- At the start of a session, run `git pull`. At the end, commit and push. Never leave work uncommitted when switching PCs.
- Keep large outputs (checkpoints, logs, datasets) out of git and out of OneDrive sync churn. Put them in `.gitignore`d folders.
- Claude's own memory is per-PC. Anything Claude must know on both machines belongs in this file or in the repo, not in memory.

## Running on the GPU cluster
- All technical how-to for the university cluster (SSH, Slurm, upload/submit/poll/download loop) lives in `CLUSTER.md`. Read it before any "run X on the cluster" request and follow it, without asking at each step.
- Also read it when the user asks about a cluster job in any form ("did my job finish?", "get my results"): it says how to find the job and continue from where it stopped.
- Job IDs are logged in the local, gitignored `jobs.log`; downloaded results go to `outputs/`.
- Keep project content in this file and cluster mechanics in `CLUSTER.md`. The repo must stay private, because that file names the host and username.

## Conventions
- Python with PyTorch. Keep the physics (simulator, GA) separate from the RL layer (env, policy, training).
- The user is a student. Explain the reasoning behind non-trivial choices briefly.
- Name things descriptively (files, figures, tasks, sections): never F1, T1, S2 and the like.
- No smoke jobs on the cluster; the routine is one clear job per run.
- Keep the file count low; prefer extending an existing file over adding a new one.
