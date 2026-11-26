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

## The research question (set by the user, 2026-11-26)
- **At the same design cost, can a controller that steers GA produce designs that are at least as good as plain GA on every metric, and better on at least one?** Our method beats GA only if it is >= GA on all metrics; a gain on one metric bought with a loss on another does not count.
- The metrics (`rl/ga_comparison.py`), each a margin over GA = log-ratio, > 0 means better: final crosstalk, final efficiency, final worst-mode crosstalk, and speed (average over all pauses of ln(C_GA / C) at equal design cost). The **score** of a design is its smallest margin: score >= 0 exactly when it is at least as good as GA on all four.
- Runs that answer it (`train_rl_controller.py --reward ...`):
  - `beat_ga`: trained on the score itself (reward = change of the score per chunk, sums to the final score). This is the run that asks the research question.
  - `crosstalk`: trained on the final crosstalk only (job 1355); it asks the narrower question "can crosstalk be lowered at all?". Its other metrics are only measured.
  - Both test against plain GA on the same 11 test problems, metric by metric (`test_margins.png`, [test_summary]).
- Other questions from the list below (transfer across sizes, robustness, ablations) need their own runs later.

## What RL could improve (the claims we test)
Final crosstalk is only one of them. The plan (`context/main.pdf`, sections 1.3 and 2.3) names four weaknesses of GA: static hand-tuned hyperparameters, local greedy dynamics (plateaus, poor basins), uniform treatment of modes, and no learning across problem instances. Each improvement below says what RL would change, through which action, how it is measured, and what Stage A has shown so far. All comparisons are at equal forward/backward-pass budget against a tuned vanilla GA, on the padded score.

1. **Better final quality** (lower C_r on sorters, higher f_M on circuits).
   - Via: kicks out of bad basins, learned annealing, focus knob.
   - Measured by: C1 (>=25% lower C_r on T1-T3).
   - Stage A so far: on T1 (d=55, M=5) all 11 instances end at the same padded C_r (~2.04%, spread ~1%), so we do not yet know whether a better optimum exists. The RL agent in Stage B will show it.
2. **Faster convergence at equal quality** (fewer iterations or propagations to the same C_r).
   - Via: step-size multiplier, annealing.
   - Measured by: C3 (>=40% fewer iterations to threshold; stands as a separate result if final quality is only matched), using t(C_r <= 0.05) and iterations to GA's final quality.
   - Stage A so far: GA is within 1% of its final padded value at ~iteration 1300; at iteration 500 it is still ~6% above it. That tail is the room for this claim.
3. **Learned trade-off between fidelity, crosstalk and efficiency** (state-dependent schedule of alpha, beta, gamma instead of per-task manual tuning; the original work needed beta raised to 2.6 for the circuit).
   - Via: objective re-weighting.
   - Measured by: mean efficiency, f_M, C_r together (the trade-off curve), not one number.
   - Stage A so far: GA at N=55, M=5 has efficiency only ~13%, so this axis has room.
4. **Adaptive per-mode weighting** (no mode left behind).
   - Via: focus knob kappa, w_n ∝ (1-f_n)^kappa; generalises the manual re-weighting used in the original work.
   - Measured by: worst-mode fidelity (secondary metric) and the spread across modes.
   - Stage A so far: GA already equalises efficiency with a fixed rule; its worst mode is ~2.4-2.6% vs a 2.04% mean.
5. **Escape from stagnation.**
   - Via: perturbation trigger (smoothed random kick on the worst-gradient plane, partial WFM sweep, revert to best-so-far), triggered by plateau indicators such as sign agreement between iterations.
   - Measured by: C_r on runs that stall.
   - Stage A so far: no plateaus or trapped runs on T1; it may matter more on the circuit and OAM tasks, or at other d and M.
6. **Amortisation and transfer** (one policy trained per task family, then every new design in that family gets the gain with no tuning and negligible overhead, ~60 network evaluations per design; this is a goal of its own, separate from improving a single run).
   - Via: the whole policy, trained on random instances of a family.
   - Measured by: C4 (on held-out d in {40, 70} and M in {3, 4}, zero-shot keeps >=70% of the in-distribution gain). Also: does the best GA hyperparameter set differ between setups? If it is the same everywhere, there is little to amortise.
   - Stage A so far: not tested. Our instance generator only varies the problem at one size (d=55); the 78-mode dataset now allows d up to 78 (so d=70).
7. **Robustness** of the gain to hardware imperfections.
   - Measured by: C5 (+-1 px mask misalignment, 8-bit phase quantisation), reported as a stress test.
8. **Understanding, whatever the headline result** (the ablations are results too).
   - Ablations by action group (step-size only / weights only / kicks only / full) show which kind of decision helps (done on the trained agent).
   - A manuscript is planned if C1 or C3 holds.

## Work plan (from context/main.pdf)
- **Stage A: baseline reproduction. This gates all RL work.**
  1. Differentiable MPLC simulator (exact base-paper config).
  2. Re-implement WFM and GA and reproduce the anchor numbers within ±20%.
  3. Log optimisation traces (20 seeds per task) to characterise stagnation and fix T_max.
- **Stage B: RL controller.**
  1. Gym-style env wrapping the GA loop. Scripted constant actions must recover vanilla GA exactly.
  2. Train PPO per task family, with ablations by action group (step-size only / weights only / kicks only / full).
- **Stage C: evaluation.**
  - Tasks: T1 random speckle sorter (d=55, M=5); T2 random 28x28 circuit (M=5, phase-fixed objective); T3 OAM sorter (d=31, M=3); T4 generalisation to held-out d in {40, 70} and M in {3, 4}.
  - Metrics:
    - Primary: total crosstalk C_r (sorters) and matrix fidelity f_M (circuits).
    - Secondary: mean efficiency, worst-mode fidelity, and iterations to C_r <= 0.05.
  - All comparisons at equal forward/backward-pass budget.
  - Stats: N_s=30 seeds, paired design, median and IQR, Wilcoxon signed-rank at p<0.01 with Holm correction.
  - Success criteria:
    - C1: >=25% C_r reduction vs tuned GA on T1-T3.
    - (C2, RL-GA vs a hand-written heuristic controller, was dropped on 2026-11-25; the numbering is kept to match main.pdf.)
    - C3: >=40% faster to equal quality (alternative to C1).
    - C4: zero-shot keeps >=70% of the in-distribution gain.
    - C5: the gain survives hardware imperfections (±1 px misalignment, 8-bit phase quantisation).
- **Risks:** reward hacking (audit on held-out instances), RL sample cost (reduced 350x350 grids for training), baseline non-reproducibility (Stage A gate).

## Current status (UPDATE THIS at the end of each work session)
- Last updated: 2026-11-25 (code cleanup; Stage B1 environment built and checked)
- Stage A has run on the cluster (job 289, 36/36 designs, 1h14m, results in `outputs/wfm_vs_ga_sorter/` (renamed by the user from `wfm_vs_ga_sorter_2026-11-20_1653_job289`); only its `run.log` and figures are in git, the `.pt` files with the masks are local and in OneDrive).
  - N=55, M=5: GA crosstalk 2.09% (paper ~2%, matches), WFM 13.3% (paper ~18%, 26% lower, outside the +-20% gate); WFM/GA ratio 6.4x vs ~9x. M=3 curves and all trends match the paper. 5 planes beat 3 planes for both methods.
  - WFM gap: accepted, not a blocker. Our WFM is stronger than the paper's at M=5; the paper's WFM has a smoothing parameter `b` (lowers performance) that ours lacks, and we ran one seed. WFM is only a reference; RL is measured against GA.
  - Padded evaluation (all `[results]` numbers) is worse than the unpadded trace (GA N=55 M=5: 2.09% vs ~0.8%): GA designs on the periodic FFT grid, so some light wraps around.
  - GA is a faithful port of the authors' notebook. WFM is our own implementation (it isn't in their repo).
  - The run: WFM and GA for N in {3,6,10,15,21,28,36,45,55} x M in {3,5}, 700 px, up to 1000 iterations (GA stops early), single precision (complex64) on the cluster GPU. One cluster job (then `wfm_vs_ga_sorter.sbatch`, now `cluster_job.sbatch wfm_vs_ga_sorter.py`), no smoke jobs.
  - Job 287 ran on the CPU by mistake (PyTorch too new for the driver) and was cancelled after 4 designs; its folder `2026-11-20_1602_job287` on the cluster is not the real run.
- Data (from 2026-11-25): `data/Total_speckle_sorter_bases.mat` (212 MB, gitignored), 78 orthonormal speckle modes = the authors' 55 (modes 1-55, bit for bit their file) + our 23 (modes 56-78), with 78 target spots and channels (their triangle extended by rows 11 and 12), in the authors' format. Every script uses it; a problem with N modes takes the first N, so the basic problem (55 modes, 5 planes) is exactly the authors' and all earlier results stay valid. It is built from `data/Speckle_sorter_bases.mat` (the authors' file, 158 MB, gitignored, downloaded automatically) by `mplc/speckle.py`, automatically on first use (`ensure_data` in `mplc/sorter.py`). Neither file may be published (the authors' repo has no license).
  - How the 23 were made: the authors' speckles are computed (not measured) random mixtures of step-index fibre modes, made orthogonal by Gram-Schmidt (paper, sorting section). A step-index fibre with a 100 px core radius guiding exactly 78 modes (V = 17.5) holds 99.7% of the authors' 55; our 23 are the 23 directions of that fibre's mode space outside the authors' span (each fully outside it; the next candidate direction is only 0.18), mixed by a random unitary (seed 0).
  - Checks: all 78 orthonormal (ours vs theirs ~1e-16, ours vs ours ~1e-14; theirs keep their own ~4e-5), fully developed speckle like theirs (contrast 1.01 vs 0.98), ours a bit larger (rms radius 74-83 px vs 63-76) and finer, as higher-order modes are. Spots: unit power, 112-pixel channels, no overlap, nearest spot 45 px from the 400 px edge. Tiny CPU runs of `wfm_vs_ga_sorter.py`, `ga_instance_variation.py` and `rl.check_env` give identical logs before and after the switch.
- Both PCs can reach the cluster (own SSH key each, TAU VPN required).
- Decisions:
  - The GA baseline is the authors' design as is (wrap-around allowed while designing). Every reported number is the padded score (`evaluate_padded`), and the RL reward must use the padded score too, so the agent cannot be rewarded for wrap-around.
  - An "instance" is one set of 55 input speckle modes. The authors' file holds exactly one set (all 36 Stage A designs used it), so spread between instances was never measured. `make_instance` makes new instances by mixing the modes with a random unitary (seed 0 = the original set). Seeds 1-10 are the development set (choose T_max, noise level); the final evaluation must use other seeds.
- Stage A step 3 (GA across instances) done for N=55 M=5: job 299 (`ga_instance_variation`, 11 instances = original + 10 mixed, 2000 iterations, no early stop, padded score every 100 iterations, 3h11m on srvr-2). Results in `outputs/ga_instance_variation/` (renamed by the user from `ga_instance_variation_2026-11-22_1411_job299`; `run.log`, figures in git; `.pt` and `analysis.log` local). First job 298 failed on srvr-1 (broken GPU driver, see `CLUSTER.md`); the `..._1409_job299` folder on the cluster is an empty leftover from a NODE_FAIL restart.
  - Generator is valid: all 10 mixed instances are within +-1.2% of the original (padded crosstalk 2.037%); spread over mixed: 2.027-2.061%, IQR 0.9% of the median. Noise is tiny, so a 25% gain is ~25x the noise.
  - GA decays smoothly with no plateau or trapped runs, and all instances end at the same level. It reaches 5% crosstalk after 1505 propagations on every instance.
  - By the padded score GA is within 1% of its final value at ~iteration 1300 (remaining gain 5.8% after 500, 1.6% after 1000, 0.5% after 1500). So T_max = 1500 (the plan's value) is right.
  - Wrap-around confirmed: padded/unpadded crosstalk rises from 1.57 (iteration 100) to 2.79 (iteration 2000), so the late unpadded gains are partly not real. The RL reward must use the padded score.
  - Caveat: the mixed instances are nearly interchangeable (all share the same 55-dim mode space), a weak test of generalisation to different problems.
- 2026-11-25: code cleanup before Stage B (no numbers changed; checked by re-running both experiment scripts on a tiny CPU case and diffing the logs): shared log helpers moved to `mplc/run_log.py`, `run_comparison.py` renamed `wfm_vs_ga_sorter.py`, the two job files replaced by one `cluster_job.sbatch`, and no node is excluded any more (check availability before each submission, see `CLUSTER.md`).
- Decision (2026-11-25): go straight to Stage B, following the plan. No separate check of GA's settings first; the RL agent and its ablations answer which settings matter.
- Decision (2026-11-25): `mplc/algorithms.py` is the authors' WFM and GA and is never edited again. The controllable GA is a copy, `mplc/ga_stepper.py`; `rl/check_env.py` proves the two agree.
- Stage B1 done (2026-11-25): `mplc/ga_stepper.py` (GA that runs in chunks and keeps its state) and `rl/env.py` (reset/step environment, Action, observation, reward). Acceptance check `python -m rl.check_env` passes on the laptop CPU in ~1.5 min: with Action() every step, masks, crosstalk trace and design cost are identical to `run_ga`; every action kind runs.
  - Choices made in B1 that the plan left open (revisit if needed): only beta and gamma are knobs (alpha = 1, since the sign update only sees ratios); step changes multiply (per decision in [0.5, 2], total in [1/32, 32]); focus k weights modes by crosstalk_n ** k (None = the authors' efficiency equalisation); the kick hits the plane with the smallest gradient (rms 0.5 rad, ~10 px features); "wfm_sweep" = one WFM iteration from the current masks; the padded measurement after each chunk is not design cost but is counted in `padded_evaluations` (how to charge it in the equal-budget comparison is open for Stage C).
- Decision (2026-11-25): no hand-written controller and no separate pre-checks of which actions help. We use the plain-GA baseline (Stage A) to form assumptions about what can be improved, and let the RL agent find out what works; ablations by action group are done on the trained agent. A heuristic controller was written and partly run (7/10 episodes, plain GA was as good or better), then deleted at the user's request.
- Stage B3 written (2026-11-26): the full RL controller, trained directly at 55 modes and 5 planes (the user's choice; no curriculum).
  - Plan changes, each judged necessary: (1) reward = ln(crosstalk before / after) per chunk, which sums to ln(start / final) (same objective, but late relative gains are no longer invisible next to the early drop); (2) an episode ends on a design budget of propagations = plain GA's cost for 1500 iterations (45,005 at 5 planes), so interventions are paid for and comparisons are at equal compute, as the plan requires; (3) no bonus against plain GA during training (a constant per problem that would double the cost); the comparison with GA is done in the test phase.
  - Observation: 24 numbers (crosstalk in log10, plus gap to the best so far, steps since the best, the last intervention, and design budget used instead of iteration count).
  - PPO (`rl/ppo.py`, own code): actor and critic MLPs, 2 x 128 tanh units each (~40k parameters); Gaussian heads for log2 step change, beta, gamma, focus strength; categorical heads for mode weighting (authors' rule / focus) and intervention. Starts at "change nothing" (P(no intervention) 0.95, small spreads). 8 episodes per round, 10 epochs, minibatch 60, lr 3e-4, discount 1, GAE lambda 0.95, clip 0.2, entropy 0.01, target KL 0.03, running observation normalisation.
  - `train_rl_controller.py`: plain-GA baseline on the validation problems; training rounds (validation every 5 rounds, best policy kept); test of the best policy vs plain GA vs WFM; figures; resumable (`--resume`). Seeds: 1-10 development, 100-101 validation, 0 + 200-209 test (0 = the authors' original problem, comparable with Stage A), 10000+ training.
  - Default length: 60 rounds x 8 episodes. Estimated time at full size on srvr-1: ~11 min per episode, so ~3.7 days of training + ~4 h validation + ~5 h test, about 4.3 days.
  - Speed of the GPUs (measured on GA at full size): srvr-1 (RTX 5000 Ada) ~0.44 s/iteration, the 2080 Ti nodes (srvr-2, srvr-3) ~0.52 s/iteration, so srvr-1 is only ~20% faster (the FFTs are limited by memory speed, which is similar). srvr-1 has 32 GB, the others 11 GB.
- Run 1, job 1355 (started 2026-11-25 on srvr-1): reward `crosstalk`, 60 rounds x 8 episodes, ~4.3 days. Folder `outputs/train_rl_controller_2026-11-25_2054_job1355` on the cluster (made before the reward name was in folder names). After 8 rounds its validation was level with plain GA (2.027% vs 2.033%) and it was still exploring.
  - It runs the code of commit 4a8e96c (loaded at start). Resuming it with the newer code works (missing settings default to the crosstalk reward and 1 worker) but repeats its plain-GA baseline (~25 min), because the newer code also stores GA's curve.
- Run 2 (2026-11-26): reward `beat_ga`, the research question, on srvr-3 with both GPUs (`--workers 2`): ~52 min per round, ~2.5 days. Job 1514 started 2026-11-26 11:32 on srvr-3 (both GPUs at 100%), but srvr-3 stopped responding 20 min later (NODE_FAIL, nothing saved). Slurm requeued it; it is pinned to srvr-3 and waits for the node to come back (the user chose to wait). srvr-3 was also down on 2026-11-22.
  - When it starts it runs the code that is in `~/mplc_rl` on the cluster at that moment, and its log says commit f744ddf (fixed at submission). So do not upload newer code to the cluster before 1514 has started.
  - Two-GPU playing (`rl/parallel.py`): one worker process per GPU plays its share of each round's episodes; the PPO update stays in the main process, so the algorithm is unchanged. The observation scaling is updated once per round from all episodes (it was per decision before).
  - Reference GA during training: plain GA on the 2 validation problems, averaged (problems differ by only ~1%, so one curve stands in for GA on every training problem); validation and test compare against plain GA on the same problem.
  - The best policy is chosen by the validation score (crosstalk run: the validation crosstalk).
- When the runs finish: download each run folder, then `python analyse_rl_runs.py outputs/<run 1355> outputs/<run 1514>` (local, CPU, ~1-2 min) puts both runs next to GA and WFM, scored the same way, with all figures. The plan asks for 30 test problems; each run has 11. To add more: `train_rl_controller.py --resume outputs/<run> --test-seeds 0 200-229` style (finished test designs are reused; ~19 x 2 designs x ~13 min on one GPU per run).
- Not yet done: the 28x28 circuit anchor (Stage A step 2); the user decided on 2026-11-26 not to do it for now.

## Code layout
- `mplc/optics.py`: SystemConfig, angular-spectrum propagation, and the `MPLC` class (forward/backward passes, Fourier lens to the output plane). It counts "propagations" (all modes across one gap or the lens), the compute unit for comparing methods (later also GA+RL).
- `mplc/sorter.py`: the sorter task and how it is scored.
  - Data: `ensure_data` builds the 78-mode dataset in `data/` if missing (downloading the authors' file first if needed); `load_speckle_sorter` loads its first N modes into a `SorterTask`.
  - `make_instance(task, seed)`: a new problem of the same size, from a random unitary mix of the input modes (`random_unitary`).
  - Metrics: crosstalk, efficiency and localised fidelity. `evaluate_padded` is the evaluation without FFT wrap-around (it reuses one larger simulator per setup); `propagate_padded` gives the output fields it scores.
  - `History`: the optimisation trace.
- `mplc/speckle.py`: step-index fibre (LP) modes, our 23 extra speckle modes and spots, and `build_total_dataset` (NumPy/SciPy, CPU, ~30 s). The fitted fibre is in `FIBRE_CORE_RADIUS_PX`, `FIBRE_V`.
- `mplc/algorithms.py`: the authors' two design methods, gradient ascent (`run_ga`, `GAConfig`) and wavefront matching (`run_wfm`, `WFMConfig`). Frozen: never edit. `run_ga` takes an optional observe-only `on_eval` callback (used for padded checkpoints).
- `mplc/ga_stepper.py`: a copy of the authors' GA that runs in chunks (`GAStepper.run(n)`), keeps its state between them, takes new `GASettings` (step scale, beta, gamma, mode focus) and interventions (`kick`, `set_masks`), and reports per-plane gradient size and sign agreement.
- `mplc/run_log.py`: helpers shared by the experiment scripts (run folder, git commit, timestamps, GPU sync, the text tables of `run.log`).
- Experiment scripts at the top level; each script, its output folder and its job name share one name:
- `wfm_vs_ga_sorter.py`: runs both methods over a grid of N and M and writes `outputs/wfm_vs_ga_sorter_<date_time>[_job<id>]/` (one folder holds the log, `.pt` files and figures).
  - `run.log`: every number, with a fixed structure written only by code: [run], [definitions], [system], configs, [results] (one row per design, columns ready for GA+RL rows later), [per_mode] and [trace ...] for the largest design, [files]. It contains our results only, never the paper's. Nothing is printed to the console.
  - One `.pt` per design (plain dicts, `torch.load(weights_only=True)`).
- `make_figures.py`: builds `crosstalk_vs_modes.png`, `mode_gallery.png`, `crosstalk_matrix.png`, `convergence.png` from a run folder. The paper's Fig. 2 crosstalk values (read by eye, approximate) live only here.
- `ga_instance_variation.py`: GA on several instances (original + unitary-mixed), early stop off, unpadded trace plus padded checkpoints; writes `outputs/ga_instance_variation_<date_time>[_job<id>]/` (`run.log`, `instance<k>.pt`, `crosstalk_traces.png`).
- `analyse_instance_variation.py <run folder>`: reads that folder and writes `analysis.log` (validity, spread, stall points, padded vs unpadded) and `stall_analysis.png`.
- `cluster_job.sbatch <script>.py [arguments]`: the one Slurm job file for every cluster run (see `CLUSTER.md`).
- `rl/`: the RL layer, kept separate from the physics in `mplc/`.
  - `rl/ga_comparison.py`: the yardstick of the research question: `GACurve` (plain GA's metrics against design cost), `MarginTracker` (margins while a design runs), `margins`, `score`; for finished test designs `margins_against`, `summary_table`, `verdict`, and `complete_trace` (reads runs from before 2026-11-26, which recorded the worst mode only at the end).
  - `rl/env.py`: `MPLCEnv` (reset(task) / step(Action) -> observation, reward, done, info), `Action` (defaults = change nothing), `EnvConfig` (K=25, budget = plain GA's cost for 1500 iterations, reward `crosstalk` or `beat_ga`), `observation_names(reward)` (24 numbers, + 4 margins over GA with `beat_ga`; independent of grid size, N and M). `env.ga_curve` must be set for `beat_ga`.
  - `rl/ppo.py`: the controller network (`ActorCritic`), `ObservationNorm`, `play_episode` (also plain GA with model=None), `training_batch` (GAE), `ppo_update`.
  - `rl/parallel.py`: `EpisodePlayers`, one worker process per device playing episodes ("plain", "policy", "wfm" jobs) in parallel.
  - `rl/check_env.py`: the B1 acceptance check, `python -m rl.check_env` (tiny, CPU, prints PASS/FAIL).
- `train_rl_controller.py --reward beat_ga|crosstalk --workers N`: trains the controller and tests it against plain GA and WFM; writes `outputs/train_rl_controller_<reward>_<date_time>[_job<id>]/` (`run.log` with [validation_baseline], [training] per round incl. margins over GA, [test_results] incl. RL's margins, [test_summary] = the answer: per metric median margin, problems with RL >= GA, Wilcoxon p, and how many problems RL is >= GA on all four; `checkpoint.pt` (resume), `policy_best.pt` (the trained controller), `test_<method>_seed<k>.pt`, figures `test_margins.png` (the answer), `training_curves.png`, `test_comparison.png`, `test_traces.png`, `policy_behaviour.png`). `--resume <folder> --test-seeds ...` adds test problems to a finished run.
- `analyse_rl_runs.py <run> [<run> ...] [--problem k]`: finished runs side by side against GA and WFM (local, CPU); writes `outputs/rl_comparison_<date_time>/` with `analysis.log` and figures: results (`answer_margins.png`, `final_metrics.png`, `trends_during_design.png`, `training_progress.png`, `controller_behaviour.png`) and the problem itself, recomputed from the saved masks (`problem_overview.png`, `masks_compared.png` incl. RL - GA, `outputs_compared.png` in dB zoomed on the channels, `crosstalk_matrices.png` with per-mode crosstalk and efficiency).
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
- Never run project computations locally by default (the laptop has a GPU, but we do not use it). Real runs go to the cluster. A CPU-only PyTorch environment exists only for tiny tests of the code before submitting and for reading results: create it outside OneDrive, e.g. `py -3.12 -m venv C:\Users\yonic\venvs\mplc_cpu`, then `python -m pip install --use-feature=truststore "torch==2.6.0" -r requirements.txt` (the TAU VPN breaks Python's certificate check; `truststore` makes pip use Windows' certificates, and needs the `truststore` wheel installed first, downloaded with `Invoke-WebRequest`). Run scripts from the project root with `PYTHONPATH` set to it.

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
