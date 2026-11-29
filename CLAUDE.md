# MPLC_RL: RL-bootstrapped gradient optimisation of Multi-Plane Light Converters

Research project (TAU, started Nov 2026). Repo: https://github.com/yoniGit2003/MPLC_RL
Work happens on two PCs, with the folder in OneDrive. See "Working across two PCs" below.
Last updated: 2026-11-29 (the sorter plan below is the plan we follow; its code is ready; job 1355 near its end, 13% below GA on validation; beat-GA run is job 1721, waiting for srvr-1).

## The research question (set by the user, 2026-11-26; final form 2026-11-29)
- **The question:** when there are many more modes than masks (N >> M), can an RL controller that steers GA design better devices than the methods in use (WFM, vanilla GD, plain GA, tuned GA), at the same design cost?
- **Why this regime:** with many masks (M >~ N) even WFM is nearly perfect, so there is nothing to win there. With N >> M, the paper's GA is much better than WFM in crosstalk, but its efficiency is low (~13%). We build on GA (a good algorithm) instead of replacing it.
- **The physical problem decides what "better" means.** Every task has a quality number (crosstalk, fidelity, leakage) and a light number (efficiency) that trade against each other, and GA has a dial that trades them. RL+GA is better when its design lies beyond what the other methods reach at the same light, including every setting of GA's dial ("the opponents' line", defined in the sorter plan). Being much better at one thing counts, but only if no opponent could buy it by turning a dial.
- **Also reported (the user's strict form), not the verdict:** better than plain GA on every metric at once (the `score` of `rl/ga_comparison.py` >= 0).
- **Three tasks, one after the other:**
  1. **Speckle sorter** (the authors' task): the plan below. Being worked on.
  2. **Random 28x28 circuit** (the authors' "speckle mode transformer", 5 masks): quality = output fidelity (matrix fidelity f_M reported too), light = efficiency, GA's dial = gamma. The authors reached fidelity 0.96 only by giving up most of the light (their Fig. 3e); in quantum optics with n photons the success rate goes like efficiency^n. Anchor first (WFM ~0.58, GA ~0.96). Its plan is written like the sorter's when it starts.
  3. **Zernike sorter** (the authors' device, 36 modes = the first 8 rows of our triangle, 5 masks; uses named in their paper: super-resolution microscopy, exoplanet detection): one mode is very bright, so quality = leakage of the bright mode into the other channels (dB), light = efficiency, GA's dial = beta. Anchor first (their Fig. 6b, read by eye: WFM ~19%, GA a few %). Its plan is written like the sorter's when it starts.
  - Not done: the OAM sorter of the original plan (same kind of "better" as the speckle sorter; its competitors are analytic designs); LG/HG sorters (the paper calls them unusually easy with few masks).

## The sorter plan
**Outcome: two answers.** (1) At each of 5 sizes: is RL+GA's sorter better than the best of the other methods, and by how much? (2) Across sizes: as the problem gets harder, does RL help more, less, or not at all?

**Sizes** (one thing changed at a time from the main size): 28, **55** and 78 modes with 5 masks; 55 modes with 4 and 3 masks. Same budget everywhere: plain GA's cost for 1500 iterations. 11 test problems at each size, the same for every method: seed 0 (the first N modes, unmixed; at 55 exactly the authors' problem) and 200-209. No tuning or training on them.

**The verdict ("better"):**
- Every finished design is a dot: efficiency (light) and crosstalk, padded.
- The opponents' line, per test problem: the dots of WFM, vanilla GD, plain GA and tuned GA at its 4 dial settings; keep the ones no other dot beats on both numbers, joined by straight lines in (efficiency, ln crosstalk). Below the efficiency of the leftmost kept dot the line is flat at that dot's crosstalk (it has more light and less crosstalk).
- RL's margin on a problem = ln(line's crosstalk at RL's efficiency / RL's crosstalk); > 0 means RL is below the line. If RL's efficiency is beyond every opponent dot, GA gets one more dial setting on that side (smaller beta = more light) so the line reaches it.
- At each size: Wilcoxon signed-rank on the 11 margins (two-sided), yes when p < 0.01 after Holm (over the RL runs compared at that size; in `gain_vs_size.png` over every size and RL run in it) and the median margin is > 0; the size of the gain = the median margin, given as % less crosstalk (the original plan hoped for 25%). If the raw p is between 0.001 and 0.01, that size alone goes to 30 test problems.
- Reported beside it, not the verdict: the strict check against plain GA (all four margins), the worst detector, speed (cost to reach plain GA's final crosstalk).
- RL's measuring cost: RL measures the padded design after every chunk (60 per design), not charged to its budget. Check: the measuring cost as a fraction X of the budget, and how much plain GA gains in its last X of iterations (its own trace). If RL's median margin is larger, the verdict stands; otherwise the opponents are rerun with that extra budget.

**The opponents, each at its fair best (per size):**
- WFM: as is. Plain GA: the authors' settings.
- Tuned GA (`tune_baselines.py`): the step-size schedule (step falls to x step_end by the end, step_end in {0.7, 0.5, 0.35, 0.25}) with the lowest mean final crosstalk on development problems 1, 2; then that schedule at the dial beta in {1, 2, 4, 8} (authors: 2; gamma 0) on the test problems: 4 dots.
- Vanilla GD: learning rate in {0.01, 0.03, 0.1} with the lowest mean final crosstalk on development problems 1, 2; then the test problems: 1 dot.

**RL:**
- Main size: job 1355 (reward `crosstalk`) and job 1721 (reward `beat_ga`), two dots.
- Other sizes: the one of the two with the larger median margin at the main size, without retraining (`train_rl_controller.py --init-policy <policy_best.pt> --n-modes N --planes M --rounds 0`; also plays plain GA and WFM there). Where it does not win, a network trained at that size (~4 days each, hardest first, two at a time if two GPUs are free). The answer says which: "one network works everywhere" (strongest) or "needs its own training".
- Not luck: if only one of 1355 and 1721 wins at the main size, it is trained again with `--seed 1`; the win is claimed only if that run wins too.
- If neither wins at the main size: train one network at 55 modes, 3 masks (the most room). A win there = "RL helps only when it is very hard"; a loss = the sorter's answer is no, explained with the behaviour figures. Tasks 2 and 3 go ahead either way.

**Extra checks, main size only:** robustness (`compare_methods.py --robustness 11`: 8-bit phase, +-1 px shifts, verdict redone); what RL did (`controller_behaviour.png`).

**Figures:** per size, from `compare_methods.py`: `crosstalk_vs_light.png` (the answer: all dots and the line), `final_metrics.png`, `answer_margins.png` (strict check), `trends_during_design.png`, `training_progress.png`, `controller_behaviour.png`, `problem_overview.png`, `masks_compared.png`, `outputs_compared.png`, `crosstalk_matrices.png`, and `robustness.png` at the main size. Across sizes: `gain_vs_size.png` (median margin with its spread against size, easy to hard; marked where yes). `answer_vs_tuned_ga.png` goes (tuned GA is in the line).

**Not done for the sorter:** the regime map (job 289 and the paper's Fig. 2 already show GA worsening with N/M; the 5 sizes give GA where we test), ablations by action group (tuned GA's line already asks whether a fixed schedule is enough), the hand-written controller.

**If something breaks:** a failed GPU or job is rerun unchanged; if GA is still improving at the end of the budget at some size, that is reported and the budget stays the same for all.

## Progress checklist
Tick an item as soon as it is done, and say "code ready" vs "run" apart: code that exists but has not run is not a result.

Sorter, code
- [x] Simulator in the paper's configuration, the authors' GA and our WFM, the 78-mode dataset
- [x] Environment around GA, "do nothing" = the authors' GA exactly (`rl/check_env.py` passes)
- [x] PPO controller and training script (one GPU), testing at another size without retraining (`--init-policy ... --rounds 0`), a second training with `--seed`
- [x] Vanilla GD, tuned-GA schedules, robustness test, Wilcoxon and Holm
- [x] `tune_baselines.py`: step size and GD chosen by lowest crosstalk, then GA's dial settings on the test problems (`--betas` adds one); checked tiny
- [x] `compare_methods.py`: the opponents' line and verdict (`crosstalk_vs_light.png`, analysis.log, `comparison.pt`), the measuring-cost check, robustness verdict, one size per comparison, `--sizes` for `gain_vs_size.png`; checked tiny
- [x] `--no-early-stop` removed from `wfm_vs_ga_sorter.py` (only the dropped regime map used it)

Sorter, runs
- [x] Stage A: WFM and GA reproduce the anchor at 55 modes, 5 masks (job 289); GA over 11 problems, noise ~1%, budget 1500 iterations (job 299)
- [x] Hand-written controller (job 1350): worse than GA, dropped
- [ ] RL, reward `crosstalk` (job 1355): training done 2026-11-29, test due ~midnight
- [ ] RL, reward `beat_ga` (job 1721): waiting for srvr-1, ~4 days once running
- [ ] Opponents (tuned GA's 4 dial settings, vanilla GD) at the 5 sizes (~60 GPU hours; one job per size; after 1721 has started)
- [ ] Verdict at the main size (needs 1355, 1721, the opponents)
- [ ] RL at the other 4 sizes without retraining (~15 GPU hours)
- [ ] Only if needed: networks trained at other sizes, the repeat with `--seed 1`, 30 test problems at a borderline size
- [ ] Robustness at the main size
- [ ] `gain_vs_size.png` and the sorter's answer

Later tasks
- [ ] Random 28x28 circuit (task code, anchor, RL, opponents, verdict)
- [ ] Zernike sorter (task code, anchor, RL, opponents, verdict)

**What we know and don't (2026-11-29):**
- Known if job 1355's test agrees: RL can push crosstalk below GA's level (validation 1.76% vs 2.03%). Plain GA stays at ~2.03-2.06% however long it runs (job 299, to 2000 iterations), so GA was not at the best design reachable, and a controller found a better one. First real evidence for the idea.
- Not known: (1) what job 1355 did to efficiency (it never optimised it), so whether it is below the opponents' line; (2) whether 1721 is; (3) whether a tuned GA's line already reaches it; (4) whether it holds at the other sizes; (5) how much efficiency can improve at all (GA ~13%, WFM ~14.5%; with few masks there may be a physical limit).

**Next, in order** (the user approves every cluster run first; estimates on one GPU):
1. When job 1355 finishes (~midnight 2026-11-29): download it and run `python -m experiments.compare_methods outputs/<run 1355>`: a first look (the opponents are only plain GA and WFM until the tuned ones exist).
2. Once job 1721 is running: upload the new code (CLUSTER.md), then the opponents, one job per size: `experiments/tune_baselines.py --n-modes N --planes M` for (55,5), (28,5), (78,5), (55,4), (55,3).
3. When job 1721 finishes: `python -m experiments.compare_methods outputs/<1355> outputs/<1721> outputs/<tune_baselines 55x5>`: the verdict at the main size, then the decisions of the plan (which network goes to the other sizes, repeat run, or the 55x3 training).
4. RL at the other 4 sizes (`train_rl_controller.py --init-policy outputs/<run>/policy_best.pt --n-modes N --planes M --rounds 0`), then `compare_methods` per size (the RL folder and that size's tune_baselines folder), then `python -m experiments.compare_methods --sizes outputs/<comparison 1> ... outputs/<comparison 5>` for `gain_vs_size.png`.
5. Robustness at the main size (`--robustness 11`); networks trained per size only where needed.
6. Then the circuit, then the Zernike sorter.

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
- Problem seeds (`make_instance`): 0 = the authors' original set; 1-10 development (Stage A decisions, tuning the opponents); 100-101 validation; 0 and 200-209 test; 10000+ training. No decision may be taken on test problems.

## Decisions
- 2026-11-22: the GA baseline is the authors' design as is (wrap-around allowed while designing); everything is scored padded, including every RL reward.
- 2026-11-22: an "instance" (problem) = one set of input modes; new ones come from mixing the modes with a random unitary.
- 2026-11-25: go straight to Stage B; no separate check of GA's settings first.
- 2026-11-25: `mplc/algorithms.py` is the authors' WFM and GA and is never edited again; the controllable GA is a copy (`mplc/ga_stepper.py`); `rl/check_env.py` proves they agree.
- 2026-11-25: no hand-written controller (plan's C2 dropped).
- 2026-11-25: use the 78-mode dataset from now on.
- 2026-11-25: train directly at 55 modes and 5 planes (no curriculum). Plan changes judged necessary: reward ln(crosstalk before / after) per chunk (same objective, but late gains visible); episodes end on plain GA's design budget (45,005 propagations at 5 planes), so interventions are paid for; no bonus against GA during training.
- 2026-11-26: the research question; the `beat_ga` reward; prefer the strongest free GPU; never exclude a node by default, check availability before each submission.
- 2026-11-29: one GPU per training run (two-GPU code removed, srvr-3 unreliable); the beat-GA run is job 1721 on srvr-1.
- 2026-11-29: vanilla GD = GA's objective with equal mode weights, all masks updated at once by Adam from one forward and one backward pass, same budget in propagations (so 3x GA's iterations at 5 planes). Tuned GA = a fixed schedule (step size falling to x step_end, constant beta, gamma).
- 2026-11-29: layout: experiments in `experiments/` (run as modules), cluster files in `cluster/`, all ways of playing a design in `rl/designs.py`; `analyse_rl_runs.py` became `compare_methods.py`; a training run no longer draws its own test figures (it calls compare_methods on itself).
- 2026-11-29: the plan above (user): the verdict is the opponents' line, because the physical problem decides what "better" means; the strict "better on every metric than plain GA" is reported beside it. Three tasks: speckle sorter, random 28x28 circuit, Zernike sorter (replaces the OAM sorter). The sorter is tested at 5 sizes (replaces the plan's transfer sizes d in {40, 70}, M in {3, 4}), 11 test problems each (30 only at a borderline size). Tuned GA becomes 4 dial settings instead of one chosen configuration, so choosing it "by score or by crosstalk" is gone. Dropped: the regime map, ablations by action group, the 28x28 circuit as a "not for now" item (it is task 2).
- Environment choices the plan left open (revisit if needed): only beta and gamma are knobs (alpha = 1; the sign update only sees ratios); step changes multiply (per decision in [0.5, 2], total in [1/32, 32]); focus k weights modes by crosstalk_n ** k (None = the authors' efficiency equalisation); the kick hits the plane with the smallest gradient (rms 0.5 rad, ~10 px features); "wfm_sweep" = one WFM iteration from the current masks; the padded measurement after each chunk is not design cost but is counted in `padded_evaluations` (charged by the measuring-cost check of the sorter plan).

## The project
- **MPLC:** M phase masks separated by free-space propagation, implementing a transformation on d spatial modes. Regime: few planes, many modes (d=55, M=5, 700x700 px, lambda=633 nm, dz=50 mm, 12.5 um pitch); the objective landscape is non-convex.
- **Base algorithm (build on it, do not replace):** adjoint gradient-ascent (GA) inverse design, Kupianskyi, Horsley, Phillips, APL Photonics 8, 026101 (2023), arXiv:2209.11081.
  - Objective: F = alpha*sum|<t_n,u_n>|^2 - beta*sum_{n'!=n}|<t_n',u_n>|^2 (+ a gamma background term). Update: theta <- theta + eta*sign(dF/dtheta), from one forward and one backward pass (adjoint method).
  - Published anchors: d=55, M=5 sorter crosstalk ~0.02 (GA) vs ~0.18 (WFM); 28x28 random circuit fidelity ~0.96 (GA, gamma 2.6) vs ~0.58 (WFM); 36-mode Zernike sorter (5 planes) GA a few % vs WFM ~19% (Fig. 6b, by eye).
  - Authors' code: https://github.com/structuredlightlab/gradient_ascent_phase_mask_design.git. Our GA is a faithful port of their notebook (which defaults to 3 planes and updates the masks one at a time); our WFM is our own (it is not in their repo).
- **Our idea:** wrap GA in an RL controller. GA does the heavy lifting; every K=25 iterations the agent sees a compact summary of the run (independent of grid size, N and M) and decides: step-size change, objective weights, per-mode focus, and an intervention (none, smoothed random kick, one WFM sweep, revert to the best so far). PPO with a small MLP policy (~40k parameters).

## What RL could improve (the claims, from `context/main.pdf` sections 1.3 and 2.3)
All at equal design cost, padded. The sorter plan's verdict covers 1 and 3 together; 2 and 4 are reported beside it.
1. **Better final quality** (crosstalk; fidelity on circuits). Plan criterion C1: >=25% lower crosstalk. Stage A: all problems end at ~2.04%, so whether a better optimum exists is open.
2. **Faster at equal quality.** C3: >=40% fewer iterations. Stage A: GA is still ~6% above its final value at iteration 500, so there is room.
3. **A better crosstalk/efficiency trade-off** (state-dependent beta/gamma instead of manual tuning). Stage A: efficiency is only ~13%.
4. **No mode left behind** (focus knob; worst-mode metric). Stage A: worst mode ~2.4-2.6% vs a 2.04% mean.
5. **Escape from stagnation** (kicks, revert). Stage A: no plateaus on this task; may matter elsewhere.
6. **Amortisation and transfer:** one policy for a family of setups, no re-tuning. Tested by the sorter plan's other sizes (one network trained at 55 modes, 5 masks).
7. **Robustness** to hardware errors. C5: +-1 px misalignment, 8-bit phase.
8. **Understanding:** what the controller did (`controller_behaviour.png`); ablations by action group are not done.

## Work plan (from context/main.pdf)
The original plan, for reference; where it differs, the research question, the sorter plan and the decisions above are what we follow.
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
  - `wfm_vs_ga_sorter.py` (Stage A grid) -> `analyse_wfm_vs_ga_sorter.py` (called at the end; `crosstalk_vs_modes.png`, `mode_gallery.png`, `crosstalk_matrix.png`, `convergence.png`; the paper's Fig. 2 values, read by eye, live only here).
  - `ga_instance_variation.py` (GA on many problems) -> `analyse_ga_instance_variation.py` (called at the end; `analysis.log`, `crosstalk_traces.png`, `stall_analysis.png`).
  - `train_rl_controller.py --reward beat_ga|crosstalk` (train, validate, test against GA and WFM; resumable; `--resume <folder> --test-seeds ...` adds test problems; `--init-policy <policy_best.pt> --rounds 0` tests a trained controller at another size, `--rounds N` fine-tunes it; `--seed` for a repeat training; draws `training_curves.png` and calls compare_methods on itself at the end).
  - `tune_baselines.py [--n-modes N --planes M]` (the opponents at one size: the step-size schedule and GD's learning rate with the lowest crosstalk on development problems, then the test problems with tuned GA at every dial setting, files `test_tuned-ga-b<beta>_seed<k>.pt`, and GD; resumable, `--resume <folder> --betas 0.5` adds a dial setting).
  - `compare_methods.py <folders of one size...> [--problem k] [--robustness N] [--out dir]`: WFM, vanilla GD, plain GA, tuned GA's dial settings and every RL run on the common test problems; refuses folders of different sizes. `analysis.log` ([summary], [problems], [verdict: the opponents' line] with the measuring-cost check, [strict check: against plain GA on every metric], [behaviour], [robustness] and its verdict redone), `comparison.pt` and the figures listed in the sorter plan. `compare_methods.py --sizes <comparison folders...>`: `gain_vs_size.png` and its analysis.log. Reads runs from older code too (1355, 1721).
- `cluster/`: `job.sbatch experiments/<script>.py [arguments]` (the one job file; runs the script as a module), `gpu_check.sh <node>` (2-minute GPU check). See `CLUSTER.md`.

## Folders
- `mplc/`, `rl/`: code packages. `experiments/`: the run and analysis scripts. `cluster/`: the job file and GPU check. `outputs/`: one folder per finished run (renamed by the user to the script name, e.g. `outputs/wfm_vs_ga_sorter/`). `data/`: the datasets (gitignored). `context/`: the plan, the paper, explanations.
- Context files: `main.pdf` (the 4-page plan; where it differs from the plan above, the plan above is followed), `2209.11081v1.pdf` (the GA paper), `MPLC_Conversation.pdf` (the proposal explained, RL and PPO from scratch), `gradient_ascent_phase_mask_design_link.txt`.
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
