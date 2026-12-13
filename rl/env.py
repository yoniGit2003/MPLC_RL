"""The GA design run as an environment for a controller (Stage B).

One episode = one GA design of one problem, cut into chunks of K iterations. Before each chunk the
controller picks an `Action`; after it, the environment returns what the controller sees (the
observation), a reward and whether the episode is over:

    env = MPLCEnv(mplc)
    observation = env.reset(task)
    done = False
    while not done:
        observation, reward, done, info = env.step(Action())   # Action() changes nothing

An episode of only Action() is exactly the authors' GA (checked by rl/check_env.py).

Budget: every episode gets the design cost of plain GA for `budget_iterations` iterations, in
propagations. Interventions (kick, WFM sweep, revert) cost propagations too, so a controller that
uses them gets fewer GA iterations: all comparisons are at equal compute, as the plan requires.

Four rewards (EnvConfig.reward), all on padded metrics (no FFT wrap-around, so no credit for light
a real device would lose), and all adding up over an episode to the quantity they optimise:
  "crosstalk"      ln(crosstalk before the chunk / after it); sums to ln(start / final crosstalk),
                   so only the final crosstalk is optimised (job 1355).
  "crosstalk_keep_efficiency"
                   the sorter's rule: push crosstalk down with efficiency as a floor. The change of
                   the smaller of two margins over plain GA, crosstalk and efficiency; it sums to that
                   smallest margin, which is > 0 exactly when the design has less crosstalk than plain
                   GA and no less efficiency. While efficiency is the weaker of the two, the reward
                   pushes efficiency; once it is safe, all of it goes into crosstalk.
  "beat_ga"        the change of the score over GA on all four metrics (rl/ga_comparison.py: crosstalk,
                   efficiency, worst-mode crosstalk and speed); sums to the final score, which is >= 0
                   exactly when the design is at least as good as plain GA on all four (job 1721).
  "below_curve"    the question since 2026-12-04: less crosstalk at the same light than tuned GA. The
                   change of the design's margin below tuned GA's crosstalk-against-light curve
                   (rl/ga_comparison.py LightCurve); sums to the final margin minus the flat masks' one,
                   which no action changes. Sliding along the curve (more beta, less light) earns nothing.
"crosstalk_keep_efficiency" and "beat_ga" need `env.ga_curve` (plain GA's metrics against design cost),
"below_curve" needs `env.light_curve`; without them the reward is 0.
The agent also sees the margins its reward is made of.

The interface follows Gym (reset / step) without depending on it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from mplc.algorithms import GAConfig, WFMConfig, run_wfm
from mplc.ga_stepper import GAStepper, propagations_per_iteration
from mplc.optics import MPLC
from mplc.sorter import SorterMetrics, SorterTask, evaluate_padded

from .ga_comparison import METRICS, GACurve, LightCurve, MarginTracker

REWARD_METRICS = {        # the margins over plain GA the reward's score is the smallest of
    "crosstalk": (),                                            # no margins: the crosstalk drop itself
    "crosstalk_keep_efficiency": ("crosstalk", "efficiency"),   # the sorter's rule
    "beat_ga": METRICS,                                         # all four
    "below_curve": ("below_curve",),                            # not over plain GA: below tuned GA's curve
}
CURVE_REWARD = "below_curve"
REWARDS = tuple(REWARD_METRICS)

PERTURBATIONS = ("none", "kick", "wfm_sweep", "revert_to_best")
KNOBS = ("step", "beta", "gamma", "interventions")   # what a RecordedSchedule can replay

# Allowed ranges; values outside are clipped. Beta has no upper limit here: a fixed schedule (tuned GA)
# may use any beta, and the controller's own limit is part of the controller (rl/ppo.py, beta_max).
# Until 2026-12-03 the environment cut beta at 5, which silently turned tuned GA's beta 8, 16 and 32 into 5.
STEP_CHANGE_RANGE = (0.5, 2.0)     # per decision, as in the plan
STEP_SCALE_RANGE = (1 / 32, 32.0)  # the step size after all changes, relative to the authors'
GAMMA_RANGE = (-1.0, 1.0)
FOCUS_RANGE = (0.0, 3.0)           # as in the plan


@dataclass
class EnvConfig:
    chunk_iterations: int = 25      # K: GA iterations between two decisions
    budget_iterations: int = 1500   # T_max: the budget is plain GA's design cost for this many iterations
    kick_amplitude: float = 0.5     # rms of the random phase a kick adds, radians
    kick_width_px: float = 10.0     # size of the kick's features, pixels
    seed: int = 0                   # random numbers of the kicks
    reward: str = "crosstalk"       # one of REWARDS
    ga: GAConfig = field(default_factory=lambda: GAConfig(early_stop=False))


@dataclass
class Action:
    """One decision. The defaults change nothing, i.e. they are the authors' GA."""
    step_change: float = 1.0                 # multiply the current step size by this
    beta: float = GAConfig.beta              # crosstalk penalty (alpha stays 1)
    gamma: float = GAConfig.gamma            # background weight
    focus: float | None = None               # None: the authors' mode weighting; else weight modes by crosstalk ** focus
    perturbation: str = "none"               # one of PERTURBATIONS, applied before the chunk


@dataclass(frozen=True)
class GASchedule:
    """GA with constant knobs, the same for every problem: tuned GA (experiments/baselines.py --tune-beta,
    --curve-betas). The authors' step size, no interventions and the authors' mode weighting; the defaults
    are exactly the authors' GA. (A falling step size was tried as tuned GA on 2026-11-29 and gained
    0.01 dB, so it was removed.)
    """
    beta: float = GAConfig.beta
    gamma: float = GAConfig.gamma

    def action(self, env: MPLCEnv) -> Action:
        return Action(beta=self.beta, gamma=self.gamma)


@dataclass(frozen=True)
class RecordedSchedule:
    """A controller's own recorded knob path, replayed with only some knobs switched on.

    This is how we ask which part of a trained controller's behaviour did the work. The arrays hold
    one value per decision, exactly as `rl/designs.py` recorded them during a test design, so replaying
    all of them reproduces that design (the authors' mode weighting is assumed, which is what every
    controller so far chose at test time). A knob that is switched off stays at the authors' value for
    the whole design ("interventions" off = none), so "step" alone, "beta" alone and so on are the same
    code path. "interventions" replays the recorded perturbation of each decision (job 2119's
    controller inserts WFM sweeps); a path recorded without them (job 1355's JSON) replays none.

    `knobs` is any non-empty subset of ("step", "beta", "gamma", "interventions").
    """
    step_scale: tuple[float, ...]
    beta: tuple[float, ...]
    gamma: tuple[float, ...]
    knobs: tuple[str, ...] = ("step", "beta", "gamma", "interventions")
    perturbation: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = set(self.knobs) - set(KNOBS)
        if unknown or not self.knobs:
            raise ValueError(f"knobs must be a non-empty subset of {KNOBS}; got {self.knobs}")
        if not len(self.step_scale) == len(self.beta) == len(self.gamma):
            raise ValueError("the recorded paths must have the same length")
        if self.perturbation and len(self.perturbation) != len(self.step_scale):
            raise ValueError("the recorded interventions must have one entry per decision")
        if set(self.perturbation) - set(PERTURBATIONS):
            raise ValueError(f"unknown interventions {set(self.perturbation) - set(PERTURBATIONS)}")

    def action(self, env: MPLCEnv) -> Action:
        """The action for the decision the environment is about to take (the last value is held at the end)."""
        i = min(env.decisions, len(self.step_scale) - 1)
        step = self.step_scale[i] if "step" in self.knobs else 1.0
        replay_interventions = "interventions" in self.knobs and env.decisions < len(self.perturbation)
        return Action(step_change=step / env.ga.settings.step_scale,
                      beta=self.beta[i] if "beta" in self.knobs else GAConfig.beta,
                      gamma=self.gamma[i] if "gamma" in self.knobs else GAConfig.gamma,
                      perturbation=self.perturbation[i] if replay_interventions else "none")

    @property
    def name(self) -> str:
        return "+".join(self.knobs)


# What the controller sees, in this order. All numbers are independent of the grid size and of
# the number of modes and planes, so one controller can work across problem sizes.
BASE_OBSERVATIONS = [
    "log_crosstalk", "efficiency", "fidelity",                    # now (padded), mode averages
    "crosstalk_log_change", "efficiency_change", "fidelity_change",   # during the last chunk
    "log_worst_mode_crosstalk", "log_median_mode_crosstalk", "log_best_mode_crosstalk",
    "log_largest_leak",                                           # largest share of one mode's light in one wrong channel
    "log_gradient_size", "gradient_size_spread",                  # over planes: log10 of the mean, log10 of max/min
    "sign_agreement_mean", "sign_agreement_min",                  # over planes; near 0.5 = jittering, near 1 = steady
    "gap_to_best",                                                # ln(crosstalk now / best so far); 0 = at the best
    "steps_since_best",
    "last_kick", "last_wfm_sweep", "last_revert",                 # 1 if that was the previous intervention
    "budget_used",                                                # design cost spent / budget
    "log2_step_scale", "beta", "gamma", "focus",                  # current settings (focus -1 = the authors' rule)
]


def observation_names(reward: str) -> list[str]:
    """The base observations, plus where the design stands against plain GA on the reward's metrics."""
    return BASE_OBSERVATIONS + [f"margin_{m}" for m in REWARD_METRICS[reward]]


def _clip(x: float, bounds: tuple[float, float]) -> float:
    return min(max(x, bounds[0]), bounds[1])


class MPLCEnv:
    def __init__(self, mplc: MPLC, cfg: EnvConfig | None = None):
        self.mplc = mplc
        self.cfg = cfg or EnvConfig()
        if self.cfg.reward not in REWARDS:
            raise ValueError(f"unknown reward {self.cfg.reward!r}; expected one of {REWARDS}")
        self.ga_cfg = replace(self.cfg.ga, iterations=self.cfg.budget_iterations, early_stop=False)
        self.cost_per_iteration = propagations_per_iteration(mplc.n_planes)
        self.budget = mplc.n_planes + self.cost_per_iteration * self.cfg.budget_iterations  # plain GA's design cost
        self.observation_names = observation_names(self.cfg.reward)
        self.ga_curve: GACurve | None = None         # plain GA's metrics against design cost (margin rewards)
        self.light_curve: LightCurve | None = None   # tuned GA's crosstalk against light (the "below_curve" reward)

    def reset(self, task: SorterTask) -> np.ndarray:
        """Start a new episode on `task` from flat masks."""
        self.task = task
        reward_metrics = REWARD_METRICS[self.cfg.reward]
        over_ga = reward_metrics and self.cfg.reward != CURVE_REWARD
        self.tracker = MarginTracker(self.ga_curve, reward_metrics) if over_ga and self.ga_curve else None
        self.ga = GAStepper(self.mplc, task, self.ga_cfg)
        self.generator = torch.Generator().manual_seed(self.cfg.seed)
        self.padded_evaluations = 0
        self.decisions = 0          # decisions taken so far; a RecordedSchedule replays by this index

        self.metrics = self._measure()
        self.previous_metrics = self.metrics
        self.below_curve = self._below_curve()
        self.best_crosstalk, self.best_masks = self.metrics.crosstalk, self.ga.masks.clone()
        self.steps_since_best = 0
        self.last_perturbation = "none"
        return self._observation()

    def step(self, action: Action) -> tuple[np.ndarray, float, bool, dict]:
        """Apply `action`, run one chunk of GA (shorter if the budget runs out), and report."""
        crosstalk_before = self.metrics.crosstalk
        self._apply(action)
        self.ga.run(min(self.cfg.chunk_iterations, self.iterations_left()))

        self.previous_metrics, self.metrics = self.metrics, self._measure()
        self.steps_since_best += 1
        if self.metrics.crosstalk < self.best_crosstalk:
            self.best_crosstalk, self.best_masks = self.metrics.crosstalk, self.ga.masks.clone()
            self.steps_since_best = 0

        self.decisions += 1
        done = self.iterations_left() == 0
        reward = self._reward(crosstalk_before)

        info = {
            "iteration": self.ga.iteration,
            "propagations": self.ga.propagations,              # design cost, including interventions
            "padded_evaluations": self.padded_evaluations,     # measuring cost, counted separately
            "crosstalk": self.metrics.crosstalk,
            "best_crosstalk": self.best_crosstalk,
        }
        return self._observation(), reward, done, info

    def iterations_left(self) -> int:
        """How many GA iterations the remaining budget pays for."""
        return max(0, (self.budget - self.ga.propagations) // self.cost_per_iteration)

    # ------------------------------------------------------------ internals

    def _below_curve(self) -> float:
        """The current design's margin below tuned GA's curve (0 without a curve)."""
        return self.light_curve.below(self.metrics.efficiency, self.metrics.crosstalk) if self.light_curve else 0.0

    def _reward(self, crosstalk_before: float) -> float:
        if not REWARD_METRICS[self.cfg.reward]:
            return math.log(crosstalk_before / self.metrics.crosstalk)
        if self.cfg.reward == CURVE_REWARD:
            before, self.below_curve = self.below_curve, self._below_curve()
            return self.below_curve - before
        if self.tracker is None:   # a margin reward before plain GA's curve is known (e.g. while playing plain GA itself)
            return 0.0
        score_before = self.tracker.score
        m = self.metrics
        self.tracker.update(self.ga.propagations, m.crosstalk, m.efficiency, m.crosstalk_per_mode.max().item())
        return self.tracker.score - score_before

    def _apply(self, action: Action) -> None:
        s = self.ga.settings
        s.step_scale = _clip(s.step_scale * _clip(action.step_change, STEP_CHANGE_RANGE), STEP_SCALE_RANGE)
        s.beta = max(action.beta, 0.0)
        s.gamma = _clip(action.gamma, GAMMA_RANGE)
        s.focus = None if action.focus is None else _clip(action.focus, FOCUS_RANGE)

        if action.perturbation == "none":
            pass
        elif action.perturbation == "kick":
            # Kick the plane that moves least: its gradient is the smallest, so it is the most stuck.
            plane = int(self.ga.gradient_size.argmin())
            self.ga.kick(plane, self.cfg.kick_amplitude, self.cfg.kick_width_px, self.generator)
        elif action.perturbation == "wfm_sweep":
            # One wavefront-matching iteration (a forward and a backward sweep over the masks).
            masks, _ = run_wfm(self.mplc, self.task, WFMConfig(iterations=1, eval_every=10**9), masks=self.ga.masks)
            self.ga.set_masks(masks)
        elif action.perturbation == "revert_to_best":
            self.ga.set_masks(self.best_masks)
        else:
            raise ValueError(f"unknown perturbation {action.perturbation!r}; expected one of {PERTURBATIONS}")
        self.last_perturbation = action.perturbation

    def _measure(self) -> SorterMetrics:
        """Padded metrics of the current masks. Not counted as design cost; counted in padded_evaluations."""
        self.padded_evaluations += 1
        with self.mplc.uncounted():
            return evaluate_padded(self.mplc, self.ga.masks, self.task)

    def _observation(self) -> np.ndarray:
        return np.array(list(self.observation_dict().values()), dtype=np.float32)

    def observation_dict(self) -> dict[str, float]:
        """The observation with names, for logging and reading."""
        now, before, s = self.metrics, self.previous_metrics, self.ga.settings
        per_mode = now.crosstalk_per_mode.clamp(min=1e-12)
        power = now.power_matrix / now.power_matrix.sum(dim=0, keepdim=True)  # share of each mode's light per channel
        leaks = (power - torch.diag(power.diagonal())).clamp(min=1e-12)
        gradient = self.ga.gradient_size.cpu().clamp(min=1e-30)
        agreement = self.ga.sign_agreement.cpu()

        values = {
            "log_crosstalk": math.log10(now.crosstalk),
            "efficiency": now.efficiency,
            "fidelity": now.loc_fidelity,
            "crosstalk_log_change": math.log(now.crosstalk / before.crosstalk),
            "efficiency_change": now.efficiency - before.efficiency,
            "fidelity_change": now.loc_fidelity - before.loc_fidelity,
            "log_worst_mode_crosstalk": torch.log10(per_mode.max()).item(),
            "log_median_mode_crosstalk": torch.log10(per_mode.median()).item(),
            "log_best_mode_crosstalk": torch.log10(per_mode.min()).item(),
            "log_largest_leak": torch.log10(leaks.max()).item(),
            "log_gradient_size": torch.log10(gradient.mean()).item(),
            "gradient_size_spread": torch.log10(gradient.max() / gradient.min()).item(),
            "sign_agreement_mean": agreement.mean().item(),
            "sign_agreement_min": agreement.min().item(),
            "gap_to_best": math.log(now.crosstalk / self.best_crosstalk),
            "steps_since_best": float(self.steps_since_best),
            "last_kick": float(self.last_perturbation == "kick"),
            "last_wfm_sweep": float(self.last_perturbation == "wfm_sweep"),
            "last_revert": float(self.last_perturbation == "revert_to_best"),
            "budget_used": self.ga.propagations / self.budget,
            "log2_step_scale": math.log2(s.step_scale),
            "beta": s.beta,
            "gamma": s.gamma,
            "focus": -1.0 if s.focus is None else s.focus,
        }
        if self.cfg.reward == CURVE_REWARD:
            values["margin_below_curve"] = self.below_curve
        elif REWARD_METRICS[self.cfg.reward]:
            margins = self.tracker.margins if self.tracker else {m: 0.0 for m in METRICS}
            values.update({f"margin_{m}": margins[m] for m in REWARD_METRICS[self.cfg.reward]})
        assert list(values) == self.observation_names
        return values
