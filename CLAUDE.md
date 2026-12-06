# MPLC_RL: RL-bootstrapped gradient optimisation of Multi-Plane Light Converters

Research project (TAU, started Nov 2026). Repo: https://github.com/yoniGit2003/MPLC_RL
Work happens on two PCs, with the folder in OneDrive. See "Working across two PCs" below.
Last updated: 2026-12-06 (the sorter plan below is the plan we follow. **Job 1355: RL+GA is 0.73 dB below plain GA on 11/11 test problems, but tuned GA (a constant beta 5) is 0.50 dB below RL+GA on 11/11**, and the ablation shows the controller's gain was its beta path. A bug had capped every beta at 5; fixed. **2026-12-04: beta trades light for crosstalk with no best value (job 1819), so the rival is tuned GA's whole curve. Job 1355's learned beta schedule is 0.39 dB below that curve on every test problem (job 1822): a changing beta beats every fixed beta at equal light. The question is now "less crosstalk at the same light"; the retrain with that reward (`below_curve`) is job 1824, running on srvr-1 since 2026-12-04 16:35, ~4 days. 2026-12-06, round 32/60: on validation it keeps plain GA's crosstalk with ~1.5% more light, ~0.55-0.67 dB below the curve, but that light sits between beta 1 and 2 where the curve was never measured; job 1836 (srvr-2, ~9 h) measures beta 1.25/1.5/1.75.** Job 1721 (`beat_ga`) finished and is 0.27 dB above the curve. See "The beta question").

## The research question (set by the user, 2026-11-26; final form 2026-11-29)
- **The question:** when there are many more modes than masks (N >> M), can an RL controller that steers GA design better devices than the methods in use (WFM, vanilla GD, plain GA, tuned GA), at the same design cost?
- **Why this regime:** with many masks (M >~ N) even WFM is nearly perfect, so there is nothing to win there. With N >> M, the paper's GA is much better than WFM in crosstalk, but its efficiency is low (~13%). We build on GA (a good algorithm) instead of replacing it.
- **Since 2026-12-04 (the user): less crosstalk at the same light.** GA's beta buys crosstalk with light, with no
  best value (job 1819), so "crosstalk alone" can be won by turning one dial. The question is now: can RL lower
  crosstalk while keeping (or raising) efficiency, better than every other method? Measured as dB below tuned
  GA's crosstalk-against-light curve (`rl/ga_comparison.py LightCurve`); a design above WFM-like light or below
  the sweep's range is judged on the curve's extension, which is conservative. The 2026-11-30 rule below still
  describes the plain-GA comparisons in `compare_methods.py`, which does not yet report the curve margin.
- **The physical problem decides what "better" means.** For a sorter (the user's supervisor, 2026-11-30): **crosstalk is priority one and decides on its own**; raising efficiency, or at least not hurting it, is a bonus. A small efficiency loss is not a failure; the log only calls out a median loss worse than 10%. Everything else (worst mode, fidelity, speed) is measured and shown but decides nothing. Each later task gets its own leading number in the same shape.
- **Crosstalk is given in dB as well as %** (10 log10 of the fraction; 2.05% = -16.9 dB), and a gain as both (0.69 dB = 14.7% less). Percentages of a percentage are hard to read; dB is what an optics reader expects.
- **Also reported, not the verdict:** all four margins over plain GA (`rl/ga_comparison.py`: crosstalk, efficiency, worst mode, speed; score >= 0 = at least as good on all four).
- **Three tasks, one after the other:**
  1. **Speckle sorter** (the authors' task): the plan below. Being worked on.
  2. **Random 28x28 circuit** (the authors' "speckle mode transformer", 5 masks): higher output fidelity (matrix fidelity f_M reported too) with efficiency not worse. The authors reached fidelity 0.96 only by giving up most of the light (their Fig. 3e); in quantum optics with n photons the success rate goes like efficiency^n. Anchor first (WFM ~0.58, GA ~0.96). Its plan is written like the sorter's when it starts.
  3. **Zernike sorter** (the authors' device, 36 modes = the first 8 rows of our triangle, 5 masks; uses named in their paper: super-resolution microscopy, exoplanet detection): one mode is very bright, so less leakage of that mode into the other channels (dB) with efficiency not worse. Anchor first (their Fig. 6b, read by eye: WFM ~19%, GA a few %). Its plan is written like the sorter's when it starts.
  - Not done: the OAM sorter of the original plan (same kind of "better" as the speckle sorter; its competitors are analytic designs); LG/HG sorters (the paper calls them unusually easy with few masks).

## The sorter plan
**Three questions, each with one answer and one figure:**
1. **Did RL improve GA?** RL+GA against plain GA, at 55 modes and 5 masks.
2. **Is it better than everything else in use?** RL+GA against WFM, vanilla GD and tuned GA, same size. Tuned GA is the one that rules out "you just did not tune GA properly".
3. **Does one controller work on another problem, or must it be retrained?** At 70 modes and 5 masks: the controller trained at 55 modes used as it is, against one trained there from scratch (the supervisor asked for this comparison explicitly, so the new training is a planned run, not a fallback).

**The verdict ("better"), per pair of methods on the common test problems:**
- **crosstalk margin** = ln(their crosstalk / RL's), reported in dB (`db_gain`) and as % less; **efficiency margin** = ln(RL's efficiency / theirs), reported as % more light. Both padded and final.
- **Better = clearly less crosstalk:** median crosstalk margin > 0 and Wilcoxon signed-rank p < 0.01, Holm-corrected over one controller's comparisons with the methods in use (one question: is it better than all of them? Corrected 2026-12-03, see "The beta question"). **Better than all** = that against every method in use (another controller is compared too, for transfer, but is not one of them). If the raw crosstalk p is between 0.001 and 0.01, that size alone goes to 30 test problems.
- **Efficiency is reported, not a condition.** A median loss worse than `EFFICIENCY_FLAG` (10%) is called out under the table, to be said in the write-up; it does not overturn a crosstalk win.
- Measured and shown everywhere but deciding nothing: worst-mode crosstalk, fidelity, speed (cost to reach plain GA's final crosstalk), and all four margins over plain GA.
- RL's measuring cost: RL measures the padded design after every chunk (~60 per design, `padded_evaluations`), not charged to its budget. Check: that cost as a fraction X of the budget (each measurement = (M+1) propagations on the padded grid), against how much plain GA gains in its last X of iterations. If RL's smallest crosstalk margin is larger, the verdict stands; otherwise the other methods are rerun with that extra budget.

**Sizes.** Core: **55 modes, 5 masks** (questions 1 and 2) and **70 modes, 5 masks** (question 3). Extras, only if GPUs are free and without retraining: 28x5, 78x5, 55x4, 55x3 (~1 GPU day each) — they widen the claim over the N >> M regime but no question depends on them. Same budget everywhere: plain GA's cost for 1500 iterations. 11 test problems at each size, the same for every method: seed 0 (the first N modes, unmixed; at 55 exactly the authors' problem) and 200-209. No tuning or training on them.

**The methods, each at its fair best (per size):**
- WFM: as is. Plain GA: the authors' settings.
- Vanilla GD (`baselines.py`): learning rate in {0.01, 0.03, 0.1, 0.3}, the lowest mean final crosstalk on development problems 1, 2, then the test problems. Run at every size we compare.
- Tuned GA is **no longer run** (`--tuned-ga` keeps the code). Job 1748 settled it: of seven fixed step decays the best gains **0.01 dB** (2.047% against plain GA's 2.053%) and decaying further is worse, so that family cannot explain the controller's 0.73 dB. The ablation below replaces it and is a stronger test, because it hands the fixed-schedule idea the controller's own path, which rises to 2.1x before it falls.
- **Ablation of the controller's path** (`baselines.py --schedules schedules_job1355.json`): the controller's recorded knobs replayed with only some switched on - step alone, beta alone, beta+gamma, all three (`rl/env.py RecordedSchedule`; a knob that is off stays at the authors' value). It asks which knob did the work. Replaying every knob reproduces the controller's own design bit for bit, which `rl/check_env.py`'s chain test asserts. The four variants are methods of their own in `compare_methods.py`, judged like controllers but not counted among the methods in use.

**RL:**
- `crosstalk_keep_efficiency` is the reward that matches the rule: the smaller of the crosstalk and efficiency margins over plain GA, so crosstalk is pushed with efficiency as a floor. It is the default of `train_rl_controller.py`.
- At the main size we already have job 1355 (`crosstalk`) and job 1721 (`beat_ga`). Both are judged by the rule above. A `crosstalk_keep_efficiency` run is submitted only if those two do not answer question 1 (see "If something breaks").
- At 70 modes: the better of the controllers we have, without retraining (`--init-policy <policy_best.pt> --n-modes 70 --planes 5 --rounds 0`; it also plays plain GA and WFM there), and a new training at that size. `transfer.png` puts them side by side: "one controller transfers" (strongest), "needs its own training", or "RL does not help there".
- Not luck: if exactly one controller wins at the main size, it is trained again with `--seed 1`; the win is claimed only if that run wins too.

**Extra checks, main size only:** robustness (`compare_methods.py --robustness 11`: 8-bit phase, +-1 px shifts, every method with the same error, the verdict redone); what RL did (`controller_behaviour.png`).

**The outputs.** Deciding: the numbers of `analysis.log` ([summary] per method and [verdict] per pair), `crosstalk_vs_light.png` (less crosstalk than each method, the efficiency change, and every problem's crosstalk against efficiency), `final_metrics.png`, and `transfer.png` for question 3. Supporting: `trends_during_design.png`, `training_progress.png`, `controller_behaviour.png`, `answer_margins.png` (all four margins over plain GA), `crosstalk_matrices.png` (bright diagonal on a dark background; RL's background should be visibly darker), `outputs_compared.png`, `masks_compared.png`, `problem_overview.png`, `robustness.png`. Across sizes: `gain_vs_size.png`.

**Everything is recorded, not just crosstalk:** every design's trace holds crosstalk, efficiency, worst-mode crosstalk and fidelity at every pause, plus the settings chosen, the interventions, the measuring cost and the masks; training rounds record all four metrics for the training and the validation designs, with plain GA's level beside them.

**Not done for the sorter:** the regime map (job 289 and the paper's Fig. 2 already show GA worsening with N/M), ablations by action group (tuned GA already asks whether a fixed schedule is enough), the hand-written controller.

**If something breaks:**
- A failed GPU or job is rerun unchanged.
- If GA is still improving at the end of the budget at some size, that is reported and the budget stays the same for all.
- If neither 1355 nor 1721 answers question 1 (1355 lost efficiency, 1721 did not lower crosstalk), one `crosstalk_keep_efficiency` run at the main size is submitted (~4 days).
- If RL loses at the main size even then, the sorter's answer is no, explained with the behaviour figures; tasks 2 and 3 still go ahead.

## Progress checklist
Tick an item as soon as it is done, and say "code ready" vs "run" apart: code that exists but has not run is not a result.

Sorter, code
- [x] Simulator in the paper's configuration, the authors' GA and our WFM, the 78-mode dataset
- [x] Environment around GA, "do nothing" = the authors' GA exactly (`rl/check_env.py` passes)
- [x] PPO controller and training script (one GPU), testing at another size without retraining (`--init-policy ... --rounds 0`), a second training with `--seed`
- [x] Vanilla GD, tuned-GA schedules, robustness test, Wilcoxon and Holm
- [x] `baselines.py` (was `tune_baselines.py`): vanilla GD at any size, and the ablation that replays a controller's path knob by knob; tuned GA behind `--tuned-ga`, not run
- [x] `compare_methods.py`: the two-number verdict per pair (`crosstalk_vs_light.png`, analysis.log, `comparison.pt`), `transfer.png`, the measuring-cost check, robustness verdict, one size per comparison, `--sizes` for `gain_vs_size.png`
- [x] Reward `crosstalk_keep_efficiency` (the rule itself), the script's default
- [x] Every metric recorded: fidelity in every trace, the measuring cost, all four metrics per training round and per validation
- [x] `--no-early-stop` removed from `wfm_vs_ga_sorter.py` (only the dropped regime map used it)

Sorter, runs
- [x] Stage A: WFM and GA reproduce the anchor at 55 modes, 5 masks (job 289); GA over 11 problems, noise ~1%, budget 1500 iterations (job 299)
- [x] Hand-written controller (job 1350): worse than GA, dropped
- [x] RL, reward `crosstalk` (job 1355): finished 2026-11-29, downloaded, analysed; beats plain GA and WFM on crosstalk on all 11 test problems
- [ ] RL, reward `beat_ga` (job 1721): running on srvr-1 since 2026-11-29 23:43, ~4 days
- [x] The other methods at 55x5 (jobs 1772, 1773) and vanilla GD at the other sizes (1774-1778), downloaded 2026-12-03
- [x] Question 2 for job 1355: **no**, tuned GA (constant beta 5) beats it by 0.50 dB on 11/11
- [x] Code: beta on a log2 scale with a limit of 64, the env's beta cap removed (2026-12-03, `rl.check_env` passes)
- [ ] The beta sweep redone above 5 (job 1819) and the retrain with reward `crosstalk` starting from tuned GA (job 1821): both queued 2026-12-03
- [ ] 70x5: the trained controller without retraining, plus that size's other methods (~1 GPU day)
- [ ] 70x5: a controller trained there (~4 days), then question 3 and `transfer.png`
- [ ] Robustness at the main size
- [ ] Only if needed: a `crosstalk_keep_efficiency` run, the repeat with `--seed 1`, 30 test problems at a borderline size
- [ ] Optional if GPUs are free: 28x5, 78x5, 55x4, 55x3 without retraining, then `gain_vs_size.png`

Later tasks
- [ ] Random 28x28 circuit (task code, anchor, RL, opponents, verdict)
- [ ] Zernike sorter (task code, anchor, RL, opponents, verdict)

**What we know and don't (2026-11-30):**
- **Known (job 1355, 11 test problems, `outputs/rl_crosstalk_55modes_5masks/analysis.log`):** RL+GA reaches 1.735% crosstalk against plain GA's 2.051%, i.e. **0.73 dB / 15.5% less, better on 11 of 11 problems** (Wilcoxon p = 0.000977, Holm 0.00195), and 8.77 dB below WFM. It costs **1.5% less efficiency** (12.67% vs 12.87%), consistently but tiny. Worst-mode crosstalk 2.14% vs 2.55%, fidelity +0.2%. It reaches plain GA's final crosstalk at **70% of the design cost** on every problem. The measuring cost is 2.0% of the budget and plain GA gains 0.003 dB in its last 2.0%, so it cannot explain the win.
- **How it does it (the behaviour section):** a **two-knob continuation schedule**, the same on all 11 problems. The step size rises from 1.08x to **2.1x at ~20% of the budget**, then falls to **0.21x** at the end; **beta moves the other way**, from 2.39 down to **1.17 at ~20%**, then up to **3.30** at the end (gamma wobbles +0.08 / -0.09 / +0.11 with it). That is "fidelity first, crosstalk suppression later", the continuation schedule `context/main.pdf` section 2.3 predicted. The per-mode focus is never used (-1 on all 660 decisions) and no kick, WFM sweep or revert is ever chosen at test time, though the sampled actions used all three throughout training: the policy learned that interventions do not help here, not that it never tried them.
- **Reporting trap, found 2026-11-30:** the behaviour summary first printed only each knob's mean, and beta's mean is 2.005 - the authors' value - because its U-shape averages back to its start. A knob's mean hides any schedule, so the summary now prints start / lowest / highest / end with where in the budget each falls.
- **Corrected 2026-12-03 by the ablation:** the step-size path does nothing on its own (2.051%, = plain GA); the gain was the beta path, and a constant beta 5 does better still. See "The beta question".
- Not known: (1) what beta above 5 does (the sweep was capped at 5 by a bug); (2) whether a controller that can reach high beta beats tuned GA (the retrain); (3) whether job 1721 does better or worse on crosstalk; (4) whether a gain carries to 70 modes without retraining; (5) how much efficiency can improve at all (GA ~12.9%, WFM ~14.4%).

## The beta question (raised 2026-11-30, answered in part 2026-12-03)
**What jobs 1772 and 1773 found at 55x5** (11 test problems, medians, `outputs/comparison/55modes_5masks/analysis.log`):

| Method | Crosstalk | dB | Efficiency |
|---|---|---|---|
| WFM | 13.161% | -8.81 | 14.44% |
| Vanilla GD (lr 0.3) | 2.392% | -16.21 | |
| Plain GA | 2.051% | -16.88 | 12.87% |
| RL+GA, job 1355 | 1.735% | -17.61 | 12.67% |
| **Tuned GA, constant beta 5** | **1.547%** | **-18.10** | 12.39% |

- **Tuned GA beats job 1355's controller** by 0.50 dB (12.1% less crosstalk) on 11 of 11 problems
  (p = 0.000977, Holm 0.039), for 2% less light. It reaches plain GA's final crosstalk at 8% of the budget.
- **The ablation says the controller's gain was its beta path, not its step size:** replaying only its step
  path gives 2.051% (= plain GA, nothing); only its beta path 1.787%; beta + gamma 1.749%; everything 1.742%.
  So the "continuation schedule" story above is wrong about the step size, and a constant beta 5 beats the path.
- Beta on the development problems 1 and 2 (crosstalk / efficiency): 1 → 2.777% / 13.19%, 2 → 2.053% / 12.91%,
  4 → 1.630% / 12.52%, 5 → 1.552% / 12.42%. Still falling at 5.

**The sweep without the cap (job 1819, development problems 1 and 2, 2026-12-03 evening): beta buys crosstalk with light.**

| beta | Crosstalk | vs plain GA | Efficiency | Light lost vs plain GA |
|---|---|---|---|---|
| 2 (authors) | 2.053% | | 12.91% | |
| 5 | 1.552% | -1.21 dB | 12.42% | 3.8% |
| 8 | 1.435% | -1.56 dB | 12.11% | 6.2% |
| 16 | 1.336% | -1.87 dB | 11.69% | 9.4% |
| 32 | 1.297% | -1.99 dB | 11.22% | 13.1% |
| 64 | 1.262% | -2.11 dB | 10.38% | 19.6% |

- Crosstalk keeps falling, ever more slowly, while the light lost keeps growing: there is no best beta, only a
  **trade-off curve**. "Lowest crosstalk wins" therefore picks the top of any grid (64 here, and it would pick 128).
- So **"crosstalk alone decides" does not work as a verdict on this task**: any method can lower crosstalk by
  turning one dial and paying light. The supervisor's rule assumed the efficiency change would be tiny; here it is 20%.
- **Job 1355's controller sits roughly on this curve** (1.735% at 12.67% efficiency; the curve gives about 1.76-1.79%
  there, between beta 2 and 4). It behaved like a constant beta of about 3: it moved along the curve, not below it.
- **Job 1821 was put on hold** (`scontrol hold 1821`, 2026-12-03 ~23:15; `scontrol release 1821` undoes it): it would
  have started at beta 64, the controller's own limit, with a reward that only pays for crosstalk.
- **The question as the user now puts it (2026-12-03): can RL lower crosstalk while keeping or raising efficiency,
  better than every other method?** That is a design **below tuned GA's curve**: less crosstalk at the same light.
  Sliding along the curve is trading, which any fixed beta can do.
- **A hint that it can** (designs we already have, each against a fixed beta that delivers the same light; the curve
  is interpolated between beta 2 and 4 on the two development problems, so plain GA itself reads -0.10 dB):
  the controller's **beta path alone is 0.41 dB below the curve** (1.787% at 12.83% efficiency, where a fixed beta
  gives ~1.97%); beta + gamma 0.21 dB; the whole controller 0.11 dB; its step path -0.12 dB (nothing). Low beta
  early and high beta late cuts crosstalk 13% for 0.3% of the light; its other moves spent light, which its
  crosstalk-only reward did not mind.
- **Confirmed (job 1822, 2026-12-04): a beta that changes during the design beats every fixed beta at equal light.**
  Tuned GA's curve on the 11 test problems (medians, efficiency / crosstalk): beta 2 12.87% / 2.051%, 2.5 12.76% /
  1.891%, 3 12.68% / 1.781%, 3.5 12.58% / 1.693%, 4 12.51% / 1.629%, 5 12.39% / 1.547%, 64 10.28% / 1.285%.
  Each design against its own problem's curve, at its own efficiency (dB below the curve, > 0 = better):

  | Design | dB below the curve | Problems | Wilcoxon p |
  |---|---|---|---|
  | **Job 1355's beta path alone** (replayed) | **+0.39** [+0.23, +0.52] | 9/9 in range; on the other 2 it has *more* light than plain GA and 0.5 dB less crosstalk | 0.0039 |
  | Its beta + gamma path | +0.15 | 10/10 | 0.002 |
  | Its whole path (replayed) | +0.19 | 10/11 | 0.003 |
  | Job 1355's controller | +0.10 | 10/11 | 0.005 |
  | Its step path alone | -0.14 | 0/8 | |
  | Job 1721's controller (`beat_ga`) | **-0.27** | 0/11 | 0.001 |
  | Vanilla GD | -1.95 | 1/11 | |

  So the beta schedule job 1355 learned (beta 2.4 → 1.2 at ~20% of the budget → 3.3 at the end) gives ~0.4 dB
  (~9%) less crosstalk than any fixed beta delivering the same light. The controller's other moves (gamma, the
  step size) spent light, which a crosstalk-only reward did not mind, and diluted that to 0.1 dB. Job 1721's
  reward (`beat_ga`, all four metrics) traded worse than a fixed beta: +0.13 dB crosstalk and +6.6% speed over
  plain GA for 0.8% less light, below plain GA on its score on 11/11.
  Still open: whether a simple hand-written beta ramp does as well (the next fair rival), and how far a
  controller trained for "below the curve" can go.
- **The retrain (decided by the user 2026-12-04): reward `below_curve`.** Each chunk's reward is the change of
  the design's margin below tuned GA's curve, which adds up to the final margin (minus the flat masks', which no
  action changes). The curve comes from the sweep's development designs (beta 1-64 on problems 1 and 2), read
  once and stored in the run. The controller starts at the authors' beta 2 (a point on the curve, margin 0),
  chooses beta on a log2 scale up to 64, and keeps every other knob; spending light on them now costs reward.
  Validation picks the policy with the largest mean margin below the curve. Folder
  `rl_below_curve_55modes_5masks_beta-max64`. Job 1821 (crosstalk only, from tuned GA) is replaced by it.
- **Then, not yet decided:** the rival is the curve. A controller is better if it has
  less crosstalk at no less light than a point on tuned GA's curve. For the retrain: start at one point beta* of
  the curve and reward the smaller of the crosstalk and efficiency margins over tuned GA at beta*
  (`crosstalk_keep_efficiency` with tuned GA as the reference instead of plain GA). Which beta* (how much light may
  be given up) is the supervisor's call; the rule's own 10% flag points at beta 16.

**A bug, found 2026-12-03: the environment cut beta at 5 for fixed schedules too** (`BETA_RANGE`, meant only
for the controller). So every design we called "beta 8, 16, 32" really ran at beta 5 (the recorded settings
say 5.0 at every decision), including job 1748's leftovers in `superseded/`. Their being bit-identical was
the cap, **not** "beta saturates" as we wrote on 2026-11-30. The files were renamed to what they are
(`dev_ga_b5_*`, `test_tuned-ga-b5_*`), the b16/b32 copies moved to `superseded/`. Fixed: the environment no
longer caps beta; the controller's limit belongs to the controller (`rl/ppo.py BETA_MAX`). What beta above 5
does is **not known yet**.

What it means: tuned GA and the controller had the same limit, and the controller did not use it (it ended its
designs at 3.3, never at 5). It chose beta itself with a spread of 0.3 around 2, so beta 5 was 10 spreads away.

**Decided by the user, 2026-12-03: retrain with reward `crosstalk`** (crosstalk decides; keep it simple).
Code ready and tested on the CPU: beta is chosen on a log2 scale like the step size (one unit doubles it),
limit 64; the run goes to `outputs/rl_crosstalk_55modes_5masks_beta-max64_beta-start<b>/`. Old
controllers (1355, 1721) load and play exactly as before (linear beta, limit 5).

**Decided by the user, 2026-12-03 (after a review of the plan): the retrain starts from tuned GA, not from beta 2**
(`--beta-start tuned`: an untrained controller plays the sweep's best constant beta). Why: job 1355 moved beta
only from 2 to 3.3 in 60 rounds and its validation crosstalk was still falling at round 60 (2.03% → 1.75%), so
a retrain from beta 2 would most likely end between plain GA and tuned GA for lack of rounds. Starting at tuned
GA, "change nothing" equals the rival, and whatever is learned beyond it is the answer to question 2.

**Two more findings of that review:**
- **The Holm rule could not pass as coded; fixed 2026-12-03 (the user's decision).** With 11 test problems the
  smallest possible p is 0.00098 (11 of 11), and `compare_methods.verdicts` corrected over every pair it printed
  (controllers and ablations against everything, ~40), so even a perfect result gave 0.039 > 0.01. Now the
  correction is per question: one controller against the methods in use (4 here, so 11 of 11 gives 0.0039); a
  comparison with another controller or ablation is its own question and keeps its plain p. The log warns if the
  problems are too few for the number of methods (more than 10 methods in use with 11 problems). Still to keep
  in mind: when several controllers exist, choose the one to claim on the validation problems, not the test problems.
- **All problems are alike**, so the controller has nothing to react to: its beta path is the same on all 11
  test problems (2.39 → 1.17 → 3.30) and replaying it gives the controller's result within ±0.02%. On this task
  "RL" is a search for one fixed schedule. It wins only if a beta that changes during the design beats the best
  constant; if it does, the next fair rival is a hand-tuned beta ramp. Where a controller can offer more than a
  constant is across problems: 70 modes without retraining, and tasks 2 and 3.
- Also: crosstalk-only with beta up to 64 may give away more than 10% of the light (beta 5 already costs 3.7%); the log flags it.

| What comes out | What we do |
|---|---|
| the redone sweep's best beta is 64, the top of its grid | the grid is too small: extend it before trusting the bar or the retrain's start |
| the redone sweep's best beta is 5 | tuned GA at 1.547% is the bar for the retrained controller |
| its best beta is above 5 | that is the new bar; the retrain's limit 64 reaches it |
| the retrained controller beats tuned GA | question 2 is answered yes; it goes to 70 modes |
| it does not | that is the result: here tuning one constant beats a learned controller, and the ablation says why. Tasks 2 and 3 still go ahead |

**Job 1721** (`beat_ga`, the old limit 5) is analysed when it ends, against the corrected tuned GA.
**Vanilla GD's best learning rate is 0.3, the top of its grid**, at 55x5 and 70x5: to be fair it should get 1.0 too (open).

**Next, in order** (the user approves every cluster run first):
1. Done 2026-12-03: code uploaded, the cluster's beta files renamed, job 1819 (the sweep redone, ~2-4 GPU h) and
   job 1821 (the retrain from tuned GA, ~4 days, starts only after 1819 succeeds) queued. When 1819 ends: check
   that its best beta is not 64 (the grid's top) and that 1821 started, download `outputs/baselines/55modes_5masks` and rerun
   `compare_methods outputs/rl_crosstalk_55modes_5masks outputs/baselines/55modes_5masks` (the comparison in
   `outputs/comparison/55modes_5masks` was redone on 2026-12-03 with the corrected labels and Holm rule, and is
   in git now; the logs and figures of two-level output folders were ignored before, and the two large figures
   `masks_compared.png` and `outputs_compared.png` stay local).
2. When job 1721 finishes: download, `compare_methods` with 1355 and the baselines.
3. When the retrain finishes: `compare_methods outputs/rl_crosstalk_55modes_5masks outputs/rl_crosstalk_55modes_5masks_beta-max64 outputs/rl_beat_ga_55modes_5masks outputs/baselines/55modes_5masks`: question 2, then the plan's decisions (which controller goes to 70 modes, the repeat with `--seed 1`).
4. 70 modes: the chosen controller with `--init-policy ... --n-modes 70 --planes 5 --rounds 0` and a new training there; tuned GA's beta there too; then question 3 and `transfer.png`.
5. Robustness at the main size (`--robustness 11`); `gain_vs_size.png` if the optional sizes ran.
6. Then the circuit, then the Zernike sorter.

### The runs
| Job | What | Where | State (2026-12-03) |
|---|---|---|---|
| 289 | Stage A: WFM and GA over N in {3..55}, M in {3,5} | srvr | done, `outputs/wfm_vs_ga_sorter/` |
| 299 | Stage A: GA on 11 problems (original + 10 mixed), N=55, M=5 | srvr-2 | done, `outputs/ga_instance_variation/` |
| 1355 | RL, reward `crosstalk`, 60 rounds x 8 episodes, commit 4a8e96c | srvr-1 | **done** 2026-11-29 23:43 (4 d 2:49), downloaded and analysed, `outputs/rl_crosstalk_55modes_5masks/` |
| 1721 | RL, reward `beat_ga`, one GPU, commit ca44a06 | srvr-1 | **done** 2026-12-04 02:31 (4 d 2:49), downloaded to `outputs/rl_beat_ga_55modes_5masks/` (the cluster folder keeps its old name `train_rl_controller_beat_ga_2026-11-29_2343_job1721`). Its score over plain GA is negative on 11/11 and it lies 0.27 dB above tuned GA's curve |
| 1748 | Tuned GA's step-size grid, beta dials and vanilla GD at 55x5, commit 0c559d7 | srvr-2 | **cancelled** after 11:26 running, replaced by the ablation plan; its finished designs are in `outputs/baselines/55modes_5masks/` and job 1763 continues there. Its tuning table is the result that killed tuned GA (above) |
| 1772 | 55x5 beta sweep (`--tune-beta`) | srvr-2 | **done** 2026-12-03 (8:03), downloaded. "Chose beta 8", which really ran at 5 (the cap bug above); its tuning table in run.log was overwritten by 1773, the `dev_ga_b*` files hold it |
| 1773 | 55x5: vanilla GD finished and the four ablations of job 1355's path | srvr-2 | **done** 2026-12-03 (9:38), downloaded to `outputs/baselines/55modes_5masks/` |
| 1774-1778 | Vanilla GD at 70x5, 78x5, 55x4, 28x5, 55x3 | srvr-2 | **done** 2026-12-03, downloaded to `outputs/baselines/<N>modes_<M>masks/` |
| 1763, 1764-1768, 1771 | earlier submissions of the same baselines | | cancelled while pending and resubmitted as 1772-1778 |
| 1819 | 55x5 beta sweep redone without the cap: beta 8, 16, 32, 64 on development problems 1, 2 (1, 2, 4, 5 reused), the winner on the 11 test problems; commit 8aa48c2 | srvr-2 | **done** 2026-12-04 00:47 (4:10): no best beta, the winner is the grid's top, 64 (see "The beta question"); downloaded |
| 1822 | 55x5: tuned GA at beta 2.5, 3, 3.5, 4 on the 11 test problems (`--curve-betas`; also `--tune-beta --schedules` so run.log lists everything in the folder); commit 23225cc | srvr-2 | **done** 2026-12-04 10:25 (9:38), downloaded and checked byte for byte |
| 1824 | **RL retrain, reward `below_curve`** (less crosstalk than tuned GA at the same light), beta on a log2 scale up to 64, starting at the authors' 2; commit 6c80a2f | srvr-1 | **running** since 2026-12-04 16:35 (a NODE_FAIL 20 s into its first start at 16:32; Slurm requeued it by itself), ~4 days, 6 d limit; folder `rl_below_curve_55modes_5masks_beta-max64` |
| 1836 | 55x5: tuned GA at beta 1.25, 1.5, 1.75 on development problems 1, 2 and the 11 test problems (everything else reused); commit eabcb7b | srvr-2 | **running** since 2026-12-06 17:50, ~9 h. Why: job 1824's controller ended at 13.0-13.1% light, between beta 1 (13.19%) and 2 (12.91%), where the curve was a straight line through two points. The true curve bends below that line, so the margin there was overstated (at round 30 the truth lies between ~+0.25 and +0.67 dB), and the test problems had no point below beta 2 at all |
| 1821 | RL retrain, reward `crosstalk`, `--beta-start tuned` (starts at the sweep's best constant beta), beta on a log2 scale up to 64; commit f8807a1 | | **cancelled** 2026-12-04 while held, replaced by 1824 (the sweep chose beta 64, so "start from the best beta" and a crosstalk-only reward no longer made sense); folder `rl_crosstalk_55modes_5masks_beta-max64_beta-start<b>`. Replaces 1820 (the same from beta 2, cancelled while pending) |
- Job 1355's results are in `outputs/rl_crosstalk_55modes_5masks/`; the local copy was verified file by file and the cluster copy deleted. Its results are in "What we know" above. During training, validation crosstalk fell 2.027% (round 5) to **1.762%** (round 50, the saved best policy). Resuming it with newer code works (missing settings default to the crosstalk reward) but repeats its plain-GA baseline (~25 min).
- `~/mplc_rl` is the only folder on the cluster again (`~/mplc_rl_next`, the staging copy for job 1748, was removed on 2026-11-30 and its results folder moved into `~/mplc_rl/outputs/baselines/55modes_5masks`).
- **The queue is busy (2026-11-30):** two other users hold srvr-2 and have 8 jobs waiting, one asking for 2 days; srvr-3 is still down and srvr-1 is ours until job 1721 ends. Our six jobs are short, so Slurm's backfill can slot them into gaps, but they may wait days. Cancelling a running job to replace it cost us srvr-2, which another user took within the hour: do not cancel a running job until its replacement is tested and ready.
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
- 2026-11-29: three tasks: speckle sorter, random 28x28 circuit, Zernike sorter (replaces the OAM sorter). Tuned GA becomes several dial settings instead of one chosen configuration, so choosing it "by score or by crosstalk" is gone. Dropped: the regime map, ablations by action group, the 28x28 circuit as a "not for now" item (it is task 2).
- 2026-11-30: the sorter's verdict is the supervisor's rule, **less crosstalk** (it replaces the "opponents' line" of 2026-11-29, which was built to weigh one metric against another; the physics does not need that). Each pair of methods is judged on crosstalk, Wilcoxon with Holm. Efficiency is reported beside it and flagged over a 10% median loss, but it is not a condition (user, 2026-11-30: "crosstalk is number 1 priority, if it got a tiny bit worse that's completely fine"). Everything else is measured and shown but decides nothing.
- 2026-11-30: every crosstalk number and gain is given in dB as well as % (user: 2.052% to 1.751% is hard to read; it is 0.69 dB). The figures put dB on the main axis with the % scale beside it.
- 2026-11-30: three questions (did RL improve GA; is it better than all the methods in use; does one controller transfer or must it be retrained), two core sizes 55x5 and 70x5, and a **new training at 70x5 as a planned run** (the supervisor asked to see transfer against retraining at least once). The other sizes (28x5, 78x5, 55x4, 55x3) are optional and run without retraining.
- 2026-11-30: new reward `crosstalk_keep_efficiency` (the smaller of the crosstalk and efficiency margins over plain GA), the default of `train_rl_controller.py`: it is the rule itself. Job 1355 (`crosstalk`) and job 1721 (`beat_ga`) are judged by the rule even though neither was trained exactly on it; a `crosstalk_keep_efficiency` run is submitted only if they leave question 1 open.
- 2026-11-30: every run records every metric (user): fidelity in every trace beside crosstalk, efficiency and the worst mode; the measuring cost (`padded_evaluations`); all four metrics per training round and per validation, with plain GA's level in the figure.
- Environment choices the plan left open (revisit if needed): only beta and gamma are knobs (alpha = 1; the sign update only sees ratios); step changes multiply (per decision in [0.5, 2], total in [1/32, 32]); focus k weights modes by crosstalk_n ** k (None = the authors' efficiency equalisation); the kick hits the plane with the smallest gradient (rms 0.5 rad, ~10 px features); "wfm_sweep" = one WFM iteration from the current masks; the padded measurement after each chunk is not design cost but is counted in `padded_evaluations` (charged by the measuring-cost check of the sorter plan).

## The project
- **MPLC:** M phase masks separated by free-space propagation, implementing a transformation on d spatial modes. Regime: few planes, many modes (d=55, M=5, 700x700 px, lambda=633 nm, dz=50 mm, 12.5 um pitch); the objective landscape is non-convex.
- **Base algorithm (build on it, do not replace):** adjoint gradient-ascent (GA) inverse design, Kupianskyi, Horsley, Phillips, APL Photonics 8, 026101 (2023), arXiv:2209.11081.
  - Objective: F = alpha*sum|<t_n,u_n>|^2 - beta*sum_{n'!=n}|<t_n',u_n>|^2 (+ a gamma background term). Update: theta <- theta + eta*sign(dF/dtheta), from one forward and one backward pass (adjoint method).
  - Published anchors: d=55, M=5 sorter crosstalk ~0.02 (GA) vs ~0.18 (WFM); 28x28 random circuit fidelity ~0.96 (GA, gamma 2.6) vs ~0.58 (WFM); 36-mode Zernike sorter (5 planes) GA a few % vs WFM ~19% (Fig. 6b, by eye).
  - Authors' code: https://github.com/structuredlightlab/gradient_ascent_phase_mask_design.git. Our GA is a faithful port of their notebook (which defaults to 3 planes and updates the masks one at a time); our WFM is our own (it is not in their repo).
- **Our idea:** wrap GA in an RL controller. GA does the heavy lifting; every K=25 iterations the agent sees a compact summary of the run (independent of grid size, N and M) and decides: step-size change, objective weights, per-mode focus, and an intervention (none, smoothed random kick, one WFM sweep, revert to the best so far). PPO with a small MLP policy (~40k parameters).

## What RL could improve (the claims, from `context/main.pdf` sections 1.3 and 2.3)
All at equal design cost, padded. The sorter plan's verdict covers 1 and 3 together (less crosstalk without paying efficiency); 2 and 4 are reported beside it.
1. **Better final quality** (crosstalk; fidelity on circuits). Plan criterion C1: >=25% lower crosstalk. Stage A: all problems end at ~2.04%, so whether a better optimum exists is open.
2. **Faster at equal quality.** C3: >=40% fewer iterations. Stage A: GA is still ~6% above its final value at iteration 500, so there is room.
3. **A better crosstalk/efficiency trade-off** (state-dependent beta/gamma instead of manual tuning). Stage A: efficiency is only ~13%.
4. **No mode left behind** (focus knob; worst-mode metric). Stage A: worst mode ~2.4-2.6% vs a 2.04% mean.
5. **Escape from stagnation** (kicks, revert). Stage A: no plateaus on this task; may matter elsewhere.
6. **Amortisation and transfer:** one policy for a family of setups, no re-tuning. The sorter plan's question 3 (55-mode controller at 70 modes, against one trained there).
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
- `rl/` (RL layer, and the playing of every design method):
  - `ga_comparison.py`: the yardstick: `GACurve`, `MarginTracker`, `margins`, `score`; for finished designs `margins_against`, `margin_statistics` / `summary_table` (Wilcoxon), `holm`, `verdict`, `complete_trace` (reads runs from before 2026-11-26).
  - `ga_comparison.py` also has `LightCurve`: tuned GA's final crosstalk against light, and `below(efficiency, crosstalk)`, a design's margin below it (the `below_curve` reward and the question since 2026-12-04).
  - `env.py`: `MPLCEnv` (reset(task) / step(Action); `env.light_curve` for the `below_curve` reward), `Action` (defaults = change nothing), `GASchedule` (fixed knob schedule = tuned GA; defaults = the authors' GA), `EnvConfig` (K=25, budget = plain GA's cost for 1500 iterations, reward), `REWARD_METRICS` (which margins over plain GA each reward's score is the smallest of: `crosstalk` none, `crosstalk_keep_efficiency` two, `beat_ga` all four), `observation_names(reward)` (24 numbers + one per margin). `env.ga_curve` must be set for the rewards that use margins.
  - `ppo.py`: `ActorCritic` (its `to_action` turns the network's numbers into an `Action`; beta on a log2 scale up to `beta_max`, or linear up to 5 for controllers before 2026-12-03; `beta_start` is what an untrained one plays), `ObservationNorm`, `training_batch` (GAE), `ppo_update`.
  - `designs.py`: one design by any method, recorded the same way: `play_episode` (GA: plain, a `GASchedule`, or the controller), `DesignPlayer` (jobs of kind wfm / gd / plain / schedule / policy on one device), `design_job`. A record holds the trace (crosstalk, efficiency, worst mode and fidelity at every pause, against design cost), the final metrics per mode, the settings chosen, the interventions, `padded_evaluations` (the measuring cost) and optionally the masks.
  - `check_env.py`: acceptance check, `python -m rl.check_env` (tiny, CPU, ~3 min, PASS/FAIL): env = authors' GA, schedule = authors' GA, every action, every reward adding up to what it optimises, what a trace records, GD's cost and progress.
- `experiments/` (each run writes one folder under `outputs/`, **named for what the run is, never for when it happened**: `rl_crosstalk_55modes_5masks/`, `baselines/55modes_5masks/`, `comparison/55modes_5masks/`. The date, the host and the Slurm job id live in that folder's `run.log`. Running the same thing again lands in the same folder and continues it, because every script skips the work whose file is already there. Each folder holds a fixed-structure `run.log` (every number; nothing printed), `.pt` records (plain dicts, `torch.load(weights_only=True)`) and figures; only `run.log`, `analysis.log` and the figures go into git):
  - `wfm_vs_ga_sorter.py` (Stage A grid) -> `analyse_wfm_vs_ga_sorter.py` (called at the end; `crosstalk_vs_modes.png`, `mode_gallery.png`, `crosstalk_matrix.png`, `convergence.png`; the paper's Fig. 2 values, read by eye, live only here).
  - `ga_instance_variation.py` (GA on many problems) -> `analyse_ga_instance_variation.py` (called at the end; `analysis.log`, `crosstalk_traces.png`, `stall_analysis.png`).
  - `train_rl_controller.py --reward crosstalk_keep_efficiency|crosstalk|beat_ga` (train, validate, test against GA and WFM; every metric recorded per round; resumable; `--resume <folder> --test-seeds ...` adds test problems; `--init-policy <policy_best.pt> --rounds 0` tests a trained controller at another size, `--rounds N` fine-tunes it; `--seed` for a repeat training; draws `training_curves.png` and calls compare_methods on itself at the end).
  - `baselines.py [--n-modes N --planes M] [--schedules <json or run folder>] [--tuned-ga]` (the other methods at one size: vanilla GD, its learning rate chosen on development problems, then the test problems; with `--schedules`, the four ablation variants of a controller's recorded path, files `test_schedule-<knobs>_seed<k>.pt`; resumable with `--resume <folder>`, which reuses every finished design).
  - `compare_methods.py <folders of one size...> [--problem k] [--robustness N] [--out dir]`: WFM, vanilla GD, plain GA, tuned GA's dial settings and every RL run on the common test problems; refuses folders of different sizes. `analysis.log` ([summary], [problems], [verdict] = each RL run against each other method on crosstalk and efficiency with the measuring-cost check, [all four margins over plain GA], [behaviour], [robustness] and its verdict redone), `comparison.pt` and the figures listed in the sorter plan. `compare_methods.py --sizes <comparison folders...>`: `gain_vs_size.png` and its analysis.log. Reads runs from older code too (1355, 1721).
- `cluster/`: `job.sbatch experiments/<script>.py [arguments]` (the one job file; runs the script as a module), `gpu_check.sh <node>` (2-minute GPU check). See `CLUSTER.md`.

## Folders
- `mplc/`, `rl/`: code packages. `experiments/`: the run and analysis scripts. `cluster/`: the job file and GPU check. `data/`: the datasets (gitignored). `context/`: the plan, the paper, explanations. `schedules_job1355.json`: the knob path job 1355's controller played, the input to the ablation.
- `outputs/`, one folder per run, named for the run: `wfm_vs_ga_sorter/`, `ga_instance_variation/`, `rl_<reward>_<N>modes_<M>masks[_no_retraining|_fine_tuned][_seed<k>]/`, `baselines/<N>modes_<M>masks/`, `comparison/<N>modes_<M>masks/` and `comparison/across_sizes/`.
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
