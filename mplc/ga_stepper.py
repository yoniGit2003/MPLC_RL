"""Gradient ascent (GA) that can pause, so a controller can steer it (Stage B).

This is a copy of the authors' GA in `algorithms.py`, which stays untouched as the baseline.
The maths is the same; the differences are only in how it is driven:
  - `run(n)` runs n iterations and stops, keeping everything needed to continue
    (masks, cached fields, per-mode weights, iteration count). Calling run(25) 60 times
    is the same as one run of 1500 iterations.
  - Between calls a controller may change `settings` or intervene (`kick`, `set_masks`).
  - It reports two plateau signals per plane: how large the gradient is, and how many
    pixels moved in the same direction as in the previous iteration.

With default settings and no interventions it gives exactly the masks of `run_ga`
(checked by rl/check_env.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .algorithms import GAConfig
from .optics import MPLC
from .sorter import History, SorterMetrics, SorterTask, sorter_metrics


@dataclass
class GASettings:
    """What a controller may change between chunks. The defaults are the authors' GA.

    The update uses only the sign of the gradient, so only the ratios of alpha, beta and
    gamma matter; alpha stays at 1 and beta/gamma are the knobs.
    """
    step_scale: float = 1.0      # multiplies the authors' phase step
    alpha: float = 1.0           # reward for light landing on the target
    beta: float = 2.0            # penalty for light in the wrong channels (crosstalk)
    gamma: float = 0.0           # reward (or, negative, penalty) for light outside all channels
    focus: float | None = None   # None: the authors' rule (weights even out efficiency across modes);
                                 # a number k >= 0: weight of mode n proportional to crosstalk_n ** k

    @classmethod
    def from_config(cls, cfg: GAConfig) -> GASettings:
        return cls(alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma)


def objective_gradient(psi: torch.Tensor, task: SorterTask, s: GASettings) -> torch.Tensor:
    """dF/dpsi* at the output plane for all modes (same as in algorithms.py)."""
    overlap = (psi * task.targets.conj()).sum(dim=(-2, -1), keepdim=True)
    return (
        -s.alpha * overlap * task.targets
        + 0.5 * (s.beta * psi * task.wrong_channels - s.gamma * psi * task.background)
    )


def propagations_per_iteration(n_planes: int) -> int:
    """Design cost of one GA iteration, in propagations (see optics.py).

    For each mask m: refresh the forward fields after mask m-1 (n_planes - m propagations, none
    for m = 0), go to the output plane and back (2), and carry the gradient back to mask m
    (n_planes - 1 - m). Summed over the masks: n_planes * (n_planes + 1), e.g. 30 for 5 planes.
    Starting a design costs n_planes more (input to the first mask, then through the others).
    """
    return n_planes * (n_planes + 1)


def smooth_noise(n_px: int, width_px: float, generator: torch.Generator) -> torch.Tensor:
    """Random pattern with features about `width_px` pixels wide, scaled to unit rms."""
    noise = torch.randn(n_px, n_px, generator=generator, dtype=torch.float64)
    f = torch.fft.fftfreq(n_px, dtype=torch.float64)
    fx, fy = torch.meshgrid(f, f, indexing="xy")
    blur = torch.exp(-2 * (math.pi * width_px) ** 2 * (fx**2 + fy**2))  # Fourier transform of a Gaussian of width width_px
    smooth = torch.fft.ifft2(torch.fft.fft2(noise) * blur).real
    return smooth / smooth.std()


class GAStepper:
    """The authors' GA, run in chunks. Usage: stepper = GAStepper(mplc, task, cfg); stepper.run(25); ..."""

    def __init__(self, mplc: MPLC, task: SorterTask, cfg: GAConfig, masks: torch.Tensor | None = None):
        self.mplc = mplc
        self.task = task
        self.cfg = cfg
        self.settings = GASettings.from_config(cfg)
        self.masks = mplc.zero_masks() if masks is None else masks.clone()
        self.iteration = 0
        self.history = History()
        self._cost_start = mplc.propagations

        # Per-mode weights in the gradient sum (see GASettings.focus). Start equal.
        self._weights = torch.ones(task.n_modes, device=mplc.device, dtype=mplc.real_dtype)
        self._fields = mplc.forward_fields(self.masks, first_plane_fields=mplc.input_to_first_plane(task.inputs))

        # Plateau signals per plane, from the latest iteration (kept on the device, read at chunk ends).
        n_planes, n_px = mplc.n_planes, mplc.cfg.n_px
        self.gradient_size = torch.zeros(n_planes, device=mplc.device)   # mean |gradient| over the pixels
        self.sign_agreement = torch.zeros(n_planes, device=mplc.device)  # fraction of pixels moved the same way as last time
        self._last_sign = torch.zeros((n_planes, n_px, n_px), device=mplc.device, dtype=torch.int8)

    @property
    def propagations(self) -> int:
        """Design cost spent so far, including interventions."""
        return self.mplc.propagations - self._cost_start

    @torch.no_grad()
    def run(self, n_iterations: int) -> None:
        """Run `n_iterations` GA iterations with the current settings."""
        mplc, task, cfg, masks, fields = self.mplc, self.task, self.cfg, self.masks, self._fields

        for _ in range(n_iterations):
            self.iteration += 1
            it = self.iteration
            step = cfg.step * (cfg.warmup_step_multiplier if it < cfg.warmup_iterations else 1.0)
            step = step * self.settings.step_scale

            for m in range(mplc.n_planes):
                if m > 0:
                    # Mask m-1 just changed, so the forward fields from plane m on are outdated.
                    mplc.forward_fields(masks, cache=fields, start=m - 1)

                psi = mplc.to_output_plane(fields[-1], masks[-1])
                grad = mplc.output_to_last_plane(objective_gradient(psi, task, self.settings))
                for p in range(mplc.n_planes - 1, m, -1):
                    grad = mplc.step_backward(grad, masks[p])

                weighted_overlap = torch.einsum("n,nyx,nyx->yx", self._weights.to(mplc.dtype), fields[m], grad.conj())
                gradient = torch.imag(torch.exp(1j * masks[m]) * weighted_overlap)
                sign = torch.sign(gradient)
                masks[m] += step * sign
                self._record_plateau_signals(m, gradient, sign)

            if it % cfg.eval_every == 0:
                # fields[-1] is current: the last mask is the only one updated since, and it is applied here.
                with mplc.uncounted():
                    metrics = sorter_metrics(mplc.to_output_plane(fields[-1], masks[-1]), task)
                self.history.record(it, self.propagations, metrics)
                self._update_weights(metrics)

    def kick(self, plane: int, amplitude: float, width_px: float, generator: torch.Generator) -> None:
        """Add a smoothed random phase (rms `amplitude` radians) to one mask, to shake the design out of a rut."""
        noise = smooth_noise(self.mplc.cfg.n_px, width_px, generator)
        self.masks[plane] += amplitude * noise.to(self.masks.device, self.masks.dtype)
        self._refresh_fields(start=plane)

    def set_masks(self, masks: torch.Tensor) -> None:
        """Replace all masks (e.g. go back to the best masks so far, or take masks from a WFM sweep)."""
        self.masks.copy_(masks)
        self._refresh_fields(start=0)

    # ------------------------------------------------------------ internals

    def _refresh_fields(self, start: int) -> None:
        """Mask `start` changed: recompute the forward fields after it. These propagations count as design cost."""
        self.mplc.forward_fields(self.masks, cache=self._fields, start=start)

    def _update_weights(self, metrics: SorterMetrics) -> None:
        device, dtype = self.mplc.device, self.mplc.real_dtype
        if self.settings.focus is None:
            if self.cfg.equalize_efficiency:  # the authors' rule: modes with low efficiency get more weight
                efficiency = metrics.efficiency_per_mode.to(device, dtype)
                self._weights = efficiency.max() / efficiency
        else:  # focus on the modes with the most crosstalk
            badness = metrics.crosstalk_per_mode.to(device, dtype).clamp(min=1e-12) ** self.settings.focus
            self._weights = badness / badness.mean()

    def _record_plateau_signals(self, plane: int, gradient: torch.Tensor, sign: torch.Tensor) -> None:
        sign = sign.to(torch.int8)
        self.gradient_size[plane] = gradient.abs().mean()
        self.sign_agreement[plane] = (sign == self._last_sign[plane]).float().mean()
        self._last_sign[plane] = sign
