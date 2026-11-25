"""The GA design run as an environment for a controller (Stage B1).

One episode = one GA design of one problem, T_max iterations, cut into chunks of K iterations.
Before each chunk the controller picks an `Action`; after it, the environment returns what the
controller sees (the observation), a reward and whether the episode is over:

    env = MPLCEnv(mplc)
    observation = env.reset(task)
    done = False
    while not done:
        observation, reward, done, info = env.step(Action())   # Action() changes nothing

An episode of only Action() is exactly the authors' GA (checked by rl/check_env.py).

Reward: how much the padded crosstalk dropped during the chunk, in percentage points. If the
final crosstalk of a plain-GA run on the same problem is given to `reset`, the last step also
adds (that baseline - final crosstalk). Padded = measured without FFT wrap-around, so the
controller gets no credit for light that a real device would lose.

The interface follows Gym (reset / step) without depending on it; an adapter can be added
when the training library is chosen (Stage B3).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import torch

from mplc.algorithms import GAConfig, WFMConfig, run_wfm
from mplc.ga_stepper import GAStepper
from mplc.optics import MPLC
from mplc.sorter import SorterMetrics, SorterTask, evaluate_padded

PERTURBATIONS = ("none", "kick", "wfm_sweep", "revert_to_best")

# Allowed ranges; values outside are clipped.
STEP_CHANGE_RANGE = (0.5, 2.0)     # per decision, as in the plan
STEP_SCALE_RANGE = (1 / 32, 32.0)  # the step size after all changes, relative to the authors'
BETA_RANGE = (0.0, 5.0)
GAMMA_RANGE = (-1.0, 1.0)
FOCUS_RANGE = (0.0, 3.0)           # as in the plan


@dataclass
class EnvConfig:
    chunk_iterations: int = 25      # K: GA iterations between two decisions
    max_iterations: int = 1500      # T_max: GA iterations per episode (from the instance-variation run)
    kick_amplitude: float = 0.5     # rms of the random phase a kick adds, radians
    kick_width_px: float = 10.0     # size of the kick's features, pixels
    seed: int = 0                   # random numbers of the kicks
    ga: GAConfig = field(default_factory=lambda: GAConfig(early_stop=False))


@dataclass
class Action:
    """One decision. The defaults change nothing, i.e. they are the authors' GA."""
    step_change: float = 1.0                 # multiply the current step size by this
    beta: float = GAConfig.beta              # crosstalk penalty (alpha stays 1)
    gamma: float = GAConfig.gamma            # background weight
    focus: float | None = None               # None: the authors' mode weighting; else weight modes by crosstalk ** focus
    perturbation: str = "none"               # one of PERTURBATIONS, applied before the chunk


# What the controller sees, in this order. All numbers are independent of the grid size and
# of the number of modes and planes, so one controller can work across problem sizes.
OBSERVATION_NAMES = [
    "crosstalk", "efficiency", "fidelity",                        # now (padded), mode averages
    "crosstalk_change", "efficiency_change", "fidelity_change",   # during the last chunk
    "worst_mode_crosstalk", "median_mode_crosstalk", "best_mode_crosstalk",
    "largest_leak",                                               # largest share of one mode's light in one wrong channel
    "log_gradient_size", "gradient_size_spread",                  # over planes: log10 of the mean, log10 of max/min
    "sign_agreement_mean", "sign_agreement_min",                  # over planes; near 0.5 = jittering, near 1 = steady
    "progress",                                                   # iteration / T_max
    "log2_step_scale", "beta", "gamma", "focus",                  # current settings (focus -1 = the authors' rule)
]


def _clip(x: float, bounds: tuple[float, float]) -> float:
    return min(max(x, bounds[0]), bounds[1])


class MPLCEnv:
    def __init__(self, mplc: MPLC, cfg: EnvConfig | None = None):
        self.mplc = mplc
        self.cfg = cfg or EnvConfig()
        self.ga_cfg = replace(self.cfg.ga, iterations=self.cfg.max_iterations, early_stop=False)

    def reset(self, task: SorterTask, baseline_crosstalk: float | None = None) -> np.ndarray:
        """Start a new episode on `task` from flat masks."""
        self.task = task
        self.baseline_crosstalk = baseline_crosstalk
        self.ga = GAStepper(self.mplc, task, self.ga_cfg)
        self.generator = torch.Generator().manual_seed(self.cfg.seed)
        self.padded_evaluations = 0

        self.metrics = self._measure()
        self.previous_metrics = self.metrics
        self.best_crosstalk, self.best_masks = self.metrics.crosstalk, self.ga.masks.clone()
        return self._observation()

    def step(self, action: Action) -> tuple[np.ndarray, float, bool, dict]:
        """Apply `action`, run one chunk of GA, and report."""
        crosstalk_before = self.metrics.crosstalk
        self._apply(action)
        self.ga.run(min(self.cfg.chunk_iterations, self.cfg.max_iterations - self.ga.iteration))

        self.previous_metrics, self.metrics = self.metrics, self._measure()
        if self.metrics.crosstalk < self.best_crosstalk:
            self.best_crosstalk, self.best_masks = self.metrics.crosstalk, self.ga.masks.clone()

        done = self.ga.iteration >= self.cfg.max_iterations
        reward = 100 * (crosstalk_before - self.metrics.crosstalk)
        if done and self.baseline_crosstalk is not None:
            reward += 100 * (self.baseline_crosstalk - self.metrics.crosstalk)

        info = {
            "iteration": self.ga.iteration,
            "propagations": self.ga.propagations,              # design cost, including interventions
            "padded_evaluations": self.padded_evaluations,     # measuring cost, counted separately
            "crosstalk": self.metrics.crosstalk,
            "best_crosstalk": self.best_crosstalk,
        }
        return self._observation(), reward, done, info

    # ------------------------------------------------------------ internals

    def _apply(self, action: Action) -> None:
        s = self.ga.settings
        s.step_scale = _clip(s.step_scale * _clip(action.step_change, STEP_CHANGE_RANGE), STEP_SCALE_RANGE)
        s.beta = _clip(action.beta, BETA_RANGE)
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
        per_mode = now.crosstalk_per_mode
        power = now.power_matrix / now.power_matrix.sum(dim=0, keepdim=True)  # share of each mode's light per channel
        leaks = power - torch.diag(power.diagonal())
        gradient = self.ga.gradient_size.cpu().clamp(min=1e-30)
        agreement = self.ga.sign_agreement.cpu()

        values = {
            "crosstalk": now.crosstalk,
            "efficiency": now.efficiency,
            "fidelity": now.loc_fidelity,
            "crosstalk_change": now.crosstalk - before.crosstalk,
            "efficiency_change": now.efficiency - before.efficiency,
            "fidelity_change": now.loc_fidelity - before.loc_fidelity,
            "worst_mode_crosstalk": per_mode.max().item(),
            "median_mode_crosstalk": per_mode.median().item(),
            "best_mode_crosstalk": per_mode.min().item(),
            "largest_leak": leaks.max().item(),
            "log_gradient_size": torch.log10(gradient.mean()).item(),
            "gradient_size_spread": torch.log10(gradient.max() / gradient.min()).item(),
            "sign_agreement_mean": agreement.mean().item(),
            "sign_agreement_min": agreement.min().item(),
            "progress": self.ga.iteration / self.cfg.max_iterations,
            "log2_step_scale": float(np.log2(s.step_scale)),
            "beta": s.beta,
            "gamma": s.gamma,
            "focus": -1.0 if s.focus is None else s.focus,
        }
        assert list(values) == OBSERVATION_NAMES
        return values
