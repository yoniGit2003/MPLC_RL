# MPLC_RL: RL-bootstrapped gradient optimisation of Multi-Plane Light Converters

Research project (TAU, started Nov 2026). Repo: https://github.com/yoniGit2003/MPLC_RL
Work happens on two PCs, with the folder in OneDrive. See "Working across two PCs" below.
Last updated: 2026-11-29 (job 1355 near its end, 13% below GA on validation; beat-GA run is job 1721, waiting for srvr-1; code reorganised into experiments/ and cluster/; vanilla GD, tuned GA, the five-method comparison, robustness and transfer written and checked tiny, not run).

## The research question (set by the user, 2026-11-26; sharpened 2026-11-29)
- **The goal:** in the hard regime of many modes and few masks (N >> M), can an RL controller that steers GA beat the methods in use (WFM, plain GA, tuned GA, possibly plain gradient descent such as Adam) at the same design cost?
- **Why this regime:** with many masks (M >~ N) even WFM is nearly perfect, so there is nothing to win there. With N >> M, the paper's GA is much better than WFM in crosstalk, but its efficiency is low (~13%) and it was not judged on much else. We build on GA (a good algorithm) instead of replacing it.
- **"Beat", strictly, per design and against plain GA: at the same design cost, at least as good on every metric and better on at least one.** A gain on one metric bought with a loss on another does not count.
- **"The methods in use", the five compared on the same test problems (`experiments/compare_methods.py`):** WFM, **vanilla GD** (Adam on all masks at once, same objective and budget; the plan cites it as not better than GA here, but a reviewer may ask), plain GA (the authors'), **tuned GA** (the plan compares against tuned GA; if RL's gain is only "a smaller step late in the run", a fixed schedule might match it, and then RL was not needed), and RL+GA. Vanilla GD and tuned GA are written and checked tiny (2026-11-29), not yet run.
- **"The regime":** so far one point, N=55 and M=5, chosen because the paper's results exist there. A claim about the regime needs several points (e.g. M in {3, 4, 5}, N in {28, 55, 78}), each with its own GA baseline; RL either trained per size or tested for transfer.
- The metrics (`rl/ga_comparison.py`), each a margin over GA = log-ratio, > 0 means better: final crosstalk, final efficiency, final worst-mode crosstalk, and speed (average over all pauses of ln(C_GA / C) at equal design cost). The **score** of a design is its smallest margin: score >= 0 exactly when it is at least as good as GA on all four.
- Runs (`train_rl_controller.py --reward ...`), both tested against plain GA on the same 11 test problems, metric by metric:
  - `beat_ga`: trained on the score itself (reward = change of the score per chunk; sums to the final score). This is the run that asks the research question (job 1721).
  - `crosstalk`: trained on the final crosstalk only (job 1355): "can crosstalk be lowered at all?". Its other metrics are only measured.
- Other questions (transfer across sizes, robustness, ablations) need their own runs later.

## Progress checklist
Tick an item as soon as it is done, and say "code ready" vs "run" apart: code that exists but has not run is not a result.

Stage A, baseline
- [x] Simulator in the paper's configuration (`mplc/optics.py`)
- [x] WFM and GA reproduce the sorter anchor at N=55, M=5 (job 289)
- [ ] 28x28 random circuit anchor (user: not for now)
- [x] GA over 11 problems, noise ~1%, T_max = 1500 (job 299)
- [x] 78-mode dataset (`mplc/speckle.py`)

Stage B, controller
- [x] Environment around GA, "do nothing" = the authors' GA exactly (`rl/check_env.py` passes)
- [x] Hand-written controller tried (job 1350): worse than GA, dropped
- [x] PPO controller and training script (one GPU since 2026-11-29)
- [ ] PPO run, reward `crosstalk` (job 1355): training done 2026-11-29, test due ~midnight
- [ ] PPO run, reward `beat_ga`, the research question (job 1721): waiting for srvr-1
- [ ] Ablations by action group (step only / weights only / interventions only): no code yet (needs an action mask in `rl/ppo.py`)

Baselines for the comparison
- [x] WFM and plain GA: run inside every RL test
- [x] Tuned GA and vanilla GD: code ready (`experiments/tune_baselines.py`, `mplc/gradient_descent.py`), checked tiny
- [ ] Tuned GA and vanilla GD: run on the cluster (~10 GPU hours)

Stage C, evaluation
- [x] Five-method comparison, numbers and figures, Wilcoxon with Holm: code ready (`experiments/compare_methods.py`), checked tiny
- [ ] ... run on the real results (needs 1355, 1721 and the baselines)
- [x] Robustness to hardware errors (plan's C5: 8-bit phase, +-1 px misalignment): code ready (`compare_methods.py --robustness N`)
- [ ] ... run
- [x] Transfer to other sizes without retraining (plan's C4): code ready (`train_rl_controller.py --init-policy ... --rounds 0`)
- [ ] ... run (after job 1721)
- [x] Map of the many-modes, few-masks regime (which (N, M) are hard for GA): code ready (`wfm_vs_ga_sorter.py --no-early-stop`)
- [ ] ... run
- [ ] 30 test problems per point (code ready: `train_rl_controller.py --resume <run> --test-seeds ...`; tune_baselines takes `--test-seeds`)
- [ ] Other tasks: OAM sorter, optical circuits

**What we know and don't (2026-11-29):**
- Known if job 1355's test agrees: RL can push crosstalk below GA's level (validation 1.76% vs 2.03%). Plain GA stays at ~2.03-2.06% however long it runs (job 299, to 2000 iterations), so GA was not at the best design reachable, and a controller found a better one. First real evidence for the idea; still below the plan's 25% (C1).
- Not known: (1) what job 1355 did to efficiency and the worst mode (it never optimised them); (2) whether RL beats GA on all metrics at once (only job 1721 answers this); (3) whether a tuned GA does as well; (4) whether it holds at other points of the regime; (5) how much efficiency can improve at all: GA ~13%, WFM ~14.5%, and with few masks there may be a physical limit.

**Next, in order** (the user approves every cluster run first; estimates on one GPU):
1. When job 1355 finishes (~midnight 2026-11-29): download it, then `python -m experiments.compare_methods outputs/<run 1355>`: does the crosstalk gain hold on the test problems, and what happened to efficiency and the worst mode?
2. Job 1721 (the research question) runs on srvr-1 after 1355, ~4 days.
3. Baselines: `experiments/tune_baselines.py` (tuning on development problems 1, 2, then 11 test problems; ~24 + 22 designs, ~10 h). On the first free GPU (srvr-2 is busy until ~2026-12-01).
4. Map of the regime: `experiments/wfm_vs_ga_sorter.py --modes 28 55 78 --planes 3 4 5 --iterations 1500 --no-early-stop` (18 designs, a few hours): where is GA weak, where is there room?
5. The full comparison: `python -m experiments.compare_methods outputs/<1355> outputs/<1721> outputs/<tune_baselines> --robustness 3`.
6. Transfer (C4): `experiments/train_rl_controller.py --init-policy outputs/<1721>/policy_best.pt --n-modes 40 --planes 4 --rounds 0` (and 70 modes, 3 planes); ~35 designs each.
7. Then: 30 test problems per point, ablations (needs code), other points of the regime, other tasks.

### The runs
| Job | What | Where | State (2026-11-29) |
|---|---|---|---|
| 289 | Stage A: WFM and GA over N in {3..55}, M in {3,5} | srvr | done, `outputs/wfm_vs_ga_sorter/` |
| 299 | Stage A: GA on 11 problems (original + 10 mixed), N=55, M=5 | srvr-2 | done, `outputs/ga_instance_variation/` |
| 1355 | RL, reward `crosstalk`, 60 rounds x 8 episodes, commit 4a8e96c | srvr-1 | round 57 of 60 at 13:40; ~89 min per round, then ~5 h of test: finishes ~midnight 2026-11-29 |
| 1721 | RL, reward `beat_ga`, one GPU, commit ca44a06 | srvr-1 | pending, starts when 1355 frees srvr-1; ~4 days once running (time limit 6 days) |
- Job 1355's cluster folder is `outputs/train_rl_controller_2026-11-25_2054_job1355` (made before the reward name was in folder names). Validation (deterministic, 2 problems) against plain GA's 2.033%: round 5 2.027%, 20 1.921%, 35 1.833%, 50 **1.762%** (13.3% lower; the saved best policy), 55 1.764%. Its clearest habit: the step size at the end of a design fell from ~1.7x to ~0.4x the authors'; WFM sweeps rose from ~1 to 2-3 per training episode; kicks, reverts and focus stayed at their untrained rates. Efficiency, worst mode and speed are not recorded during its training: only its test will show them. Resuming it with newer code works (missing settings default to the crosstalk reward) but repeats its plain-GA baseline (~25 min).
- Job 1721 runs whatever code is in `~/mplc_rl` when it starts: do not upload code other than ca44a06 before it has started.
- Failed or cancelled jobs (none hold results): 1514 (beat GA on two GPUs of srvr-3; srvr-3 failed after 20 min and then stayed down for days; cancelled 2026-11-29 and replaced by 1721 on one GPU), 287 (ran on the CPU: PyTorch too new for the driver), 298 (srvr-1's GPU driver broken that day), 1348 (moved to the faster GPU), 1350 (hand-written controller, stopped by the user after 7/10 episodes; plain GA was as good or better).

## Results so far
- **Stage A, WFM vs GA (job 289, 36 designs, 700 px, complex64, up to 1000 iterations, GA with early stop):** at N=55, M=5 GA crosstalk 2.09% (paper ~2%, matches), WFM 13.3% (paper ~18%, outside the +-20% gate). M=3 and all trends match the paper; 5 planes beat 3. Accepted WFM gap: the paper's WFM has a smoothing parameter `b` (lowers performance) that ours lacks, and we ran one seed; WFM is only a reference.
- **Padded vs unpadded:** GA designs on the periodic FFT grid, so some light wraps around. Every reported number is padded (`evaluate_padded`); GA N=55 M=5: 2.09% padded vs ~0.8% unpadded.
- **GA over 11 problems (job 299, 2000 iterations, no early stop):** mixed problems are as hard as the original (padded crosstalk 2.027-2.061% vs 2.037%; spread ~1%, so a 25% gain is ~25x the noise). GA decays smoothly with no plateaus or trapped runs and all problems end at the same level; it reaches 5% after 1505 propagations. Padded, it is within 1% of its final value at ~iteration 1300 (still 5.8% above it at 500), so T_max = 1500. The padded/unpadded ratio rises from 1.57 (iteration 100) to 2.79 (2000): late unpadded gains are partly wrap-around. Caveat: the mixed problems share one 55-dim mode space, a weak test of generalisation.
- **Hand-written controller (job 1350, 3 problems):** halving the step on plateaus and kicking was worse than plain GA (crosstalk +2.7% median; all 21 kicks hurt). Deleted.
- **GPU speed (GA at full size):** srvr-1 (RTX 5000 Ada, 32 GB) ~0.44 s/iteration, the 2080 Ti nodes (srvr-2, srvr-3, 11 GB) ~0.52 s/iteration: only ~20% apart (the FFTs are limited by memory speed).

## Data
- `data/Total_speckle_sorter_bases.mat` (212 MB, gitignored): 78 orthonormal speckle modes = the authors' 55 (modes 1-55, bit for bit their file) + our 23 (modes 56-78), with 78 target spots and channels (their triangle extended by rows 11 and 12), in the authors' format. Every script uses it; a problem with N modes takes the first N, so the basic problem (55 modes, 5 planes) is exactly the authors'.
- Built by `mplc/speckle.py` from `data/Speckle_sorter_bases.mat` (the authors' file, 158 MB, gitignored, downloaded automatically), automatically on first use (`ensure_data`). Neither file may be published (the authors' repo has no license).
- How the 23 were made: the authors' speckles are computed (not measured) random mixtures of step-index fibre modes, orthogonalised by Gram-Schmidt. A step-index fibre with a 100 px core radius guiding exactly 78 modes (V = 17.5) holds 99.7% of the authors' 55; our 23 are that fibre's 23 directions outside the authors' span (each fully outside; the next candidate only 0.18), mixed by a random unitary (seed 0). Checks: all 78 orthonormal (ours vs theirs ~1e-16, ours vs ours ~1e-14, theirs keep their own ~4e-5); fully developed speckle like theirs (contrast 1.01 vs 0.98); ours a bit larger (rms radius 74-83 px vs 63-76) and finer; spots with unit power, 112-pixel channels, no overlap, nearest spot 45 px from the 400 px edge.
- Problem seeds (`make_instance`): 0 = the authors' original set; 1-10 development (Stage A decisions); 100-101 validation; 0 and 200-209 test; 10000+ training. No decision may be taken on test problems.

## Decisions
- 2026-11-22: the GA baseline is the authors' design as is (wrap-around allowed while designing); everything is scored padded, including every RL reward.
- 2026-11-22: an "instance" (problem) = one set of input modes; new ones come from mixing the modes with a random unitary.
- 2026-11-25: go straight to Stage B; no separate check of GA's settings first.
- 2026-11-25: `mplc/algorithms.py` is the authors' WFM and GA and is never edited again; the controllable GA is a copy (`mplc/ga_stepper.py`); `rl/check_env.py` proves they agree.
- 2026-11-25: no hand-written controller (plan's C2 dropped); ablations by action group are done on the trained agent.
- 2026-11-25: use the 78-mode dataset from now on.
- 2026-11-25: train directly at 55 modes and 5 planes (no curriculum). Plan changes judged necessary: reward ln(crosstalk before / after) per chunk (same objective, but late gains visible); episodes end on plain GA's design budget (45,005 propagations at 5 planes), so interventions are paid for; no bonus against GA during training.
- 2026-11-26: the research question above; the `beat_ga` reward; prefer the strongest free GPU; never exclude a node by default, check availability before each submission.
- 2026-11-26: the 28x28 circuit anchor is not done for now.
- 2026-11-29: the goal is stated for the whole N >> M regime against the methods in use (see the research question); one GPU per training run (two-GPU code removed, srvr-3 unreliable); the beat-GA run is job 1721 on srvr-1.
- 2026-11-29: the final comparison is five methods on the same test problems: WFM, vanilla GD, plain GA, tuned GA, RL+GA (`compare_methods.py`). Vanilla GD = GA's objective with equal mode weights, all masks updated at once by Adam from one forward and one backward pass, same budget in propagations (so 3x GA's iterations at 5 planes). Tuned GA = a fixed schedule (step size falling to x step_end, constant beta, gamma), tuned one knob at a time on development problems 1, 2 and chosen by the score over plain GA (the research question; `--select crosstalk` for the match with job 1355). Both use the padded metrics at the same design costs as GA.
- 2026-11-29: layout: experiments in `experiments/` (run as modules), cluster files in `cluster/`, all ways of playing a design in `rl/designs.py`; `analyse_rl_runs.py` became `compare_methods.py`; a training run no longer draws its own test figures (it calls compare_methods on itself).
- Environment choices the plan left open (revisit if needed): only beta and gamma are knobs (alpha = 1; the sign update only sees ratios); step changes multiply (per decision in [0.5, 2], total in [1/32, 32]); focus k weights modes by crosstalk_n ** k (None = the authors' efficiency equalisation); the kick hits the plane with the smallest gradient (rms 0.5 rad, ~10 px features); "wfm_sweep" = one WFM iteration from the current masks; the padded measurement after each chunk is not design cost but is counted in `padded_evaluations` (how to charge it is open for Stage C).

## The project
- **MPLC:** M phase masks separated by free-space propagation, implementing a transformation on d spatial modes. Regime: few planes, many modes (d=55, M=5, 700x700 px, lambda=633 nm, dz=50 mm, 12.5 um pitch); the objective landscape is non-convex.
- **Base algorithm (build on it, do not replace):** adjoint gradient-ascent (GA) inverse design, Kupianskyi, Horsley, Phillips, APL Photonics 8, 026101 (2023), arXiv:2209.11081.
  - Objective: F = alpha*sum|<t_n,u_n>|^2 - beta*sum_{n'!=n}|<t_n',u_n>|^2 (+ a gamma background term). Update: theta <- theta + eta*sign(dF/dtheta), from one forward and one backward pass (adjoint method).
  - Published anchors: d=55, M=5 sorter crosstalk ~0.02 (GA) vs ~0.18 (WFM); 28x28 random circuit fidelity ~0.96 (GA) vs ~0.58 (WFM).
  - Authors' code: https://github.com/structuredlightlab/gradient_ascent_phase_mask_design.git. Our GA is a faithful port of their notebook (which defaults to 3 planes and updates the masks one at a time); our WFM is our own (it is not in their repo).
- **Our idea:** wrap GA in an RL controller. GA does the heavy lifting; every K=25 iterations the agent sees a compact summary of the run (independent of grid size, N and M) and decides: step-size change, objective weights, per-mode focus, and an intervention (none, smoothed random kick, one WFM sweep, revert to the best so far). PPO with a small MLP policy (~40k parameters).

## What RL could improve (the claims, from `context/main.pdf` sections 1.3 and 2.3)
All at equal design cost against GA, padded. The `beat_ga` run tests 1-4 together.
1. **Better final quality** (crosstalk; fidelity on circuits). Plan criterion C1: >=25% lower crosstalk. Stage A: all problems end at ~2.04%, so whether a better optimum exists is open.
2. **Faster at equal quality.** C3: >=40% fewer iterations. Stage A: GA is still ~6% above its final value at iteration 500, so there is room.
3. **A better crosstalk/efficiency trade-off** (state-dependent beta/gamma instead of manual tuning). Stage A: efficiency is only ~13%.
4. **No mode left behind** (focus knob; worst-mode metric). Stage A: worst mode ~2.4-2.6% vs a 2.04% mean.
5. **Escape from stagnation** (kicks, revert). Stage A: no plateaus on this task; may matter elsewhere.
6. **Amortisation and transfer:** one policy for a family of setups, no re-tuning. C4: zero-shot on unseen d in {40, 70}, M in {3, 4} keeps >=70% of the gain. Not tested; the 78-mode dataset allows d up to 78.
7. **Robustness** to hardware errors. C5: +-1 px misalignment, 8-bit phase.
8. **Understanding:** ablations by action group (step only / weights only / interventions only / all).

## Work plan (from context/main.pdf)
- **Stage A, baseline (gates all RL work):** (1) differentiable simulator in the paper's configuration; (2) WFM and GA reproducing the anchors within +-20%; (3) traces over many problems to characterise stagnation and fix T_max.
- **Stage B, controller:** (1) Gym-style environment around GA, where constant "do nothing" actions recover plain GA exactly; (2) PPO training, with ablations by action group. (The plan's hand-written heuristic controller was dropped.)
- **Stage C, evaluation:** tasks T1 speckle sorter (d=55, M=5), T2 random 28x28 circuit (M=5), T3 OAM sorter (d=31, M=3), T4 unseen d in {40, 70} and M in {3, 4}. Metrics: crosstalk (sorters), fidelity (circuits); efficiency, worst mode, iterations to crosstalk <= 5%. Equal design budget. 30 test problems, paired, median and IQR, Wilcoxon signed-rank p < 0.01 with Holm correction. Criteria C1, C3, C4, C5 above.
- **Risks:** reward hacking (audit on held-out problems), RL sample cost, baseline non-reproducibility.

## Code layout
Two packages, physics and RL kept apart; experiments in `experiments/` (run as modules from the project root, `python -m experiments.<script>`), each with the script that analyses its folders; cluster files in `cluster/`. A script, its output folder and its job name share one name.
- `mplc/` (physics):
  - `optics.py`: `SystemConfig`, angular-spectrum propagation, the `MPLC` class (forward/backward passes, Fourier lens). Counts "propagations" (all modes across one gap or the lens), the unit of design cost.
  - `sorter.py`: the sorter task. `ensure_data` (builds the 78-mode dataset if missing), `load_speckle_sorter` (first N modes into a `SorterTask`), `make_instance` (new problem by random unitary mixing), `problem(base, seed)` (seed 0 = the original), metrics (crosstalk, efficiency, localised fidelity), `evaluate_padded` / `propagate_padded` (no FFT wrap-around; reuses one larger simulator), `History` (the trace).
  - `speckle.py`: step-index fibre modes, our 23 extra modes and spots, `build_total_dataset` (CPU, ~30 s); the fitted fibre is `FIBRE_CORE_RADIUS_PX`, `FIBRE_V`.
  - `algorithms.py`: the authors' GA (`run_ga`, `GAConfig`) and WFM (`run_wfm`, `WFMConfig`). Frozen. `run_ga` takes an observe-only `on_eval` callback.
  - `ga_stepper.py`: copy of the authors' GA that runs in chunks (`GAStepper.run(n)`), takes `GASettings` and interventions (`kick`, `set_masks`), reports per-plane gradient size and sign agreement; `objective_gradient`, `propagations_per_iteration`.
  - `gradient_descent.py`: vanilla GD (`GDStepper`, `GDConfig`): Adam on all masks from one forward and one backward pass, GA's objective with equal mode weights; 2 x planes propagations per iteration.
  - `run_log.py`: helpers for the scripts: run folder, git commit, timestamps, GPU sync, the text tables of `run.log`, `complex_to_rgb` (picture of a complex field).
  - `speckle.py` keeps `captured_power`, unused by the code: it is the check behind "the fibre holds 99.7% of the authors' 55 modes".
- `rl/` (RL layer, and the playing of every design method):
  - `ga_comparison.py`: the yardstick: `GACurve`, `MarginTracker`, `margins`, `score`; for finished designs `margins_against`, `margin_statistics` / `summary_table` (Wilcoxon), `holm`, `verdict`, `complete_trace` (reads runs from before 2026-11-26).
  - `env.py`: `MPLCEnv` (reset(task) / step(Action)), `Action` (defaults = change nothing), `GASchedule` (fixed knob schedule = tuned GA; defaults = the authors' GA), `EnvConfig` (K=25, budget = plain GA's cost for 1500 iterations, reward `crosstalk` or `beat_ga`), `observation_names(reward)` (24 numbers, + 4 margins with `beat_ga`). `env.ga_curve` must be set for `beat_ga`.
  - `ppo.py`: `ActorCritic`, `ObservationNorm`, `to_env_action`, `training_batch` (GAE), `ppo_update`.
  - `designs.py`: one design by any method, recorded the same way: `play_episode` (GA: plain, a `GASchedule`, or the controller), `DesignPlayer` (jobs of kind wfm / gd / plain / schedule / policy on one device), `design_job`.
  - `check_env.py`: acceptance check, `python -m rl.check_env` (tiny, CPU, ~2 min, PASS/FAIL): env = authors' GA, schedule = authors' GA, every action, GD's cost and progress.
- `experiments/` (each run makes `outputs/<script name>_<date_time>[_job<id>]/` with a fixed-structure `run.log` (every number; nothing printed), `.pt` records (plain dicts, `torch.load(weights_only=True)`) and figures; only `run.log`, `analysis.log` and the figures go into git):
  - `wfm_vs_ga_sorter.py` (Stage A grid; with `--no-early-stop --iterations 1500` the map of the regime) -> `analyse_wfm_vs_ga_sorter.py` (called at the end; `crosstalk_vs_modes.png`, `mode_gallery.png`, `crosstalk_matrix.png`, `convergence.png`; the paper's Fig. 2 values, read by eye, live only here).
  - `ga_instance_variation.py` (GA on many problems) -> `analyse_ga_instance_variation.py` (called at the end; `analysis.log`, `crosstalk_traces.png`, `stall_analysis.png`).
  - `train_rl_controller.py --reward beat_ga|crosstalk` (train, validate, test against GA and WFM; resumable; `--resume <folder> --test-seeds ...` adds test problems; `--init-policy <policy_best.pt> --rounds 0` tests a trained controller at another size, `--rounds N` fine-tunes it; draws `training_curves.png` and calls compare_methods on itself at the end).
  - `tune_baselines.py` (tuned GA: step_end, then beta, gamma, one at a time; vanilla GD: learning rate; on development problems, chosen by score or crosstalk; then the test problems; resumable, `--resume <folder> --select crosstalk` re-chooses).
  - `compare_methods.py <folders...> [--problem k] [--robustness N] [--out dir]`: WFM, vanilla GD, plain GA, tuned GA and every RL run on the common test problems. `analysis.log` ([summary] median [IQR] per method, [problems], [answer against plain GA] and [against tuned GA] with Wilcoxon and Holm, [behaviour], [robustness]) and `answer_margins.png`, `answer_vs_tuned_ga.png`, `final_metrics.png`, `trends_during_design.png`, `training_progress.png`, `controller_behaviour.png`, `robustness.png`, `problem_overview.png`, `masks_compared.png`, `outputs_compared.png`, `crosstalk_matrices.png`. Reads runs from older code too (1355, 1721).
- `cluster/`: `job.sbatch experiments/<script>.py [arguments]` (the one job file; runs the script as a module), `gpu_check.sh <node>` (2-minute GPU check). See `CLUSTER.md`.

## Folders
- `mplc/`, `rl/`: code packages. `experiments/`: the run and analysis scripts. `cluster/`: the job file and GPU check. `outputs/`: one folder per finished run (renamed by the user to the script name, e.g. `outputs/wfm_vs_ga_sorter/`). `data/`: the datasets (gitignored). `context/`: the plan, the paper, explanations.
- Context files: `main.pdf` (the 4-page plan, source of truth), `2209.11081v1.pdf` (the GA paper), `MPLC_Conversation.pdf` (the proposal explained, RL and PPO from scratch), `gradient_ascent_phase_mask_design_link.txt`.
- Local only (gitignored): `jobs.log` (every cluster job), `.idea/`, `__pycache__/`.

## Working across two PCs
- The repo is in OneDrive and is also a git repo. Treat GitHub as the source of truth.
- At the start of a session, run `git pull`. At the end, commit and push. Never leave work uncommitted when switching PCs.
- Keep large outputs (checkpoints, logs, datasets) out of git and out of OneDrive sync churn. Put them in `.gitignore`d folders. No Python environment inside the project folder.
- Claude's own memory is per-PC. Anything Claude must know on both machines belongs in this file or in the repo, not in memory.
- Never run project computations locally by default (the laptop has a GPU, but we do not use it). Real runs go to the cluster. A CPU-only PyTorch environment exists only for tiny tests of the code and for analysing results: create it outside OneDrive, e.g. `py -3.12 -m venv C:\Users\yonic\venvs\mplc_cpu`, then `python -m pip install --use-feature=truststore "torch==2.6.0" -r requirements.txt` (the TAU VPN breaks Python's certificate check; `truststore` makes pip use Windows' certificates and must be installed first, from a wheel downloaded with `Invoke-WebRequest`). Run everything from the project root as modules: `python -m experiments.<script> ...`, `python -m rl.check_env`.

## Running on the GPU cluster
- All technical how-to for the university cluster (SSH, Slurm, upload/submit/poll/download loop) lives in `CLUSTER.md`. Read it before any "run X on the cluster" request and follow it, without asking at each step.
- Also read it when the user asks about a cluster job in any form ("did my job finish?", "get my results"): it says how to find the job and continue from where it stopped.
- Job IDs are logged in the local, gitignored `jobs.log`; downloaded results go to `outputs/`.
- Keep project content in this file and cluster mechanics in `CLUSTER.md`. The repo must stay private, because that file names the host and username.

## Conventions
- Python with PyTorch. Keep the physics (simulator, GA) separate from the RL layer (env, policy, training).
- The user is a student. Explain the reasoning behind non-trivial choices briefly.
- Name things descriptively (files, figures, tasks, sections): never F1, T1, S2 and the like.
- No smoke jobs on the cluster; the routine is one clear job per run. Test small on the local CPU first.
- Keep the file count low; prefer extending an existing file over adding a new one.
- Figures matter: for every experiment, plot trends (e.g. metrics against design cost) and the problem itself (masks, modes, input and output).
