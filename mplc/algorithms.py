"""The two phase-mask design methods for the speckle sorter: gradient ascent (GA) and wavefront matching (WFM).

Both take an `MPLC` simulator and a `SorterTask`, start from all-zero masks unless given
some, and return `(masks, History)`. They print nothing; everything they measure is in the
History, with the design cost in propagations (see `optics.py`).

----------------------------------------------------------------------------------------
GA: gradient-ascent design
----------------------------------------------------------------------------------------
Each iteration updates every mask once, in order. To update mask m:
  1. propagate the inputs forward to plane m,
  2. take the objective's derivative at the output plane, dF/dpsi*, and propagate it
     backward to plane m (the adjoint method, so no per-pixel numerical derivatives),
  3. move every pixel of mask m by a fixed phase step in the direction given by the
     sign of the resulting gradient.
The gradient is recomputed after each mask update because the later masks see the new one.

The objective is written as a loss to be minimised, per mode n:
  F_n = -alpha |<psi_n, phi_n>|^2  +  beta <psi_n, psi_n restricted to wrong channels>
        -  gamma <psi_n, psi_n restricted to background>
with psi_n the output field and phi_n its target. alpha rewards landing on the target,
beta penalises crosstalk, gamma rewards (or with a negative value penalises) background light.

----------------------------------------------------------------------------------------
WFM: wavefront matching
----------------------------------------------------------------------------------------
WFM sets each mask so that the input fields arriving at that plane match the target
fields propagated backward from the output. At plane m, with F_n the forward input
fields and B_n the backward target fields,

    theta_m = arg( sum_n  B_n * conj(F_n) )

is the phase that maps all F_n onto their B_n at once. Sorter targets have free
global phases, so each B_n is first rotated by the phase of its current overlap
with the output (`phase_correction`).

One iteration is a forward sweep over the masks (0 to P-1) followed by a backward
sweep (P-1 to 0), each mask using the freshly updated masks around it.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .optics import MPLC
from .sorter import History, SorterTask, sorter_metrics

# ---------------------------------------------------------------- GA


@dataclass
class GAConfig:
    iterations: int = 1500                # T_max: GA is within 1% of its final padded crosstalk by ~1300 (job 299)
    alpha: float = 1.0
    beta: float = 2.0
    gamma: float = 0.0
    step: float = 2 * math.pi / 255       # one grey level of an 8-bit phase modulator
    warmup_iterations: int = 10           # larger steps at the start to move quickly off the flat initial masks
    warmup_step_multiplier: float = 10.0
    equalize_efficiency: bool = True
    eval_every: int = 10
    early_stop: bool = True
    early_stop_delta: float = 1e-5        # minimum crosstalk improvement per evaluation (fraction)


def _objective_gradient(psi: torch.Tensor, task: SorterTask, cfg: GAConfig) -> torch.Tensor:
    """dF/dpsi* at the output plane for all modes."""
    overlap = (psi * task.targets.conj()).sum(dim=(-2, -1), keepdim=True)
    return (
        -cfg.alpha * overlap * task.targets
        + 0.5 * (cfg.beta * psi * task.wrong_channels - cfg.gamma * psi * task.background)
    )


@torch.no_grad()
def run_ga(
    mplc: MPLC,
    task: SorterTask,
    cfg: GAConfig,
    masks: torch.Tensor | None = None,
    on_eval: Callable[[int, torch.Tensor], None] | None = None,
) -> tuple[torch.Tensor, History]:
    """Design the masks. Starts from all-zero phases unless `masks` is given.

    `on_eval(iteration, masks)`, if given, is called after every metrics evaluation (every
    `cfg.eval_every` iterations). It only observes: the design itself is unchanged.
    """
    masks = mplc.zero_masks() if masks is None else masks.clone()
    n_planes = mplc.n_planes
    history = History()
    cost_start = mplc.propagations

    # Per-mode weights in the gradient sum; raised for modes sorted less efficiently so
    # the optimiser does not favour some modes at the expense of others.
    weights = torch.ones(task.n_modes, device=mplc.device, dtype=mplc.real_dtype)

    fields = mplc.forward_fields(masks, first_plane_fields=mplc.input_to_first_plane(task.inputs))

    for it in range(1, cfg.iterations + 1):
        step = cfg.step * (cfg.warmup_step_multiplier if it < cfg.warmup_iterations else 1.0)

        for m in range(n_planes):
            if m > 0:
                # Mask m-1 just changed, so the forward fields from plane m on are outdated.
                mplc.forward_fields(masks, cache=fields, start=m - 1)

            psi = mplc.to_output_plane(fields[-1], masks[-1])
            grad = mplc.output_to_last_plane(_objective_gradient(psi, task, cfg))
            for p in range(n_planes - 1, m, -1):
                grad = mplc.step_backward(grad, masks[p])

            weighted_overlap = torch.einsum("n,nyx,nyx->yx", weights.to(mplc.dtype), fields[m], grad.conj())
            masks[m] += step * torch.sign(torch.imag(torch.exp(1j * masks[m]) * weighted_overlap))

        if it % cfg.eval_every == 0:
            # fields[-1] is current: the last mask is the only one updated since, and it is applied here.
            with mplc.uncounted():
                metrics = sorter_metrics(mplc.to_output_plane(fields[-1], masks[-1]), task)
            history.record(it, mplc.propagations - cost_start, metrics)
            if on_eval is not None:
                on_eval(it, masks)

            if cfg.early_stop and it > cfg.iterations / 3 and len(history.crosstalk) > 1:
                if history.crosstalk[-2] - history.crosstalk[-1] < cfg.early_stop_delta:
                    break

            if cfg.equalize_efficiency:
                eff = metrics.efficiency_per_mode.to(mplc.device, mplc.real_dtype)
                weights = eff.max() / eff

    history.iterations_run = it
    history.propagations_total = mplc.propagations - cost_start
    return masks, history


# ---------------------------------------------------------------- WFM


@dataclass
class WFMConfig:
    iterations: int = 1000                # as in the WFM vs GA comparison; WFM has flattened long before
    phase_correction: bool = True
    eval_every: int = 10


def _matched_mask(forward: torch.Tensor, backward: torch.Tensor, mask: torch.Tensor, phase_correction: bool) -> torch.Tensor:
    """Phase mask that best maps the forward fields onto the backward fields."""
    if phase_correction:
        overlap = (backward.conj() * torch.exp(1j * mask) * forward).sum(dim=(-2, -1), keepdim=True)
        backward = backward * torch.exp(1j * torch.angle(overlap))
    return torch.angle((backward * forward.conj()).sum(dim=0))


@torch.no_grad()
def run_wfm(
    mplc: MPLC,
    task: SorterTask,
    cfg: WFMConfig,
    masks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, History]:
    """Design the masks. Starts from all-zero phases unless `masks` is given."""
    masks = mplc.zero_masks() if masks is None else masks.clone()
    n_planes = mplc.n_planes
    history = History()
    cost_start = mplc.propagations

    first_plane = mplc.input_to_first_plane(task.inputs)
    last_plane_targets = mplc.output_to_last_plane(task.targets)
    cache = None  # one buffer, reused for the backward and then the forward fields

    for it in range(1, cfg.iterations + 1):
        # Forward sweep: backward fields after mask m depend only on masks above m, which are unchanged so far.
        cache = mplc.backward_fields(last_plane_targets, masks, cache=cache)
        field = first_plane
        for m in range(n_planes):
            masks[m] = _matched_mask(field, cache[m], masks[m], cfg.phase_correction)
            if m < n_planes - 1:
                field = mplc.step_forward(field, masks[m])

        # Backward sweep: forward fields before mask m depend only on masks below m, which were just updated.
        cache = mplc.forward_fields(masks, first_plane_fields=first_plane, cache=cache)
        target = last_plane_targets
        for m in range(n_planes - 1, -1, -1):
            masks[m] = _matched_mask(cache[m], target, masks[m], cfg.phase_correction)
            if m > 0:
                target = mplc.step_backward(target, masks[m])

        if it % cfg.eval_every == 0:
            with mplc.uncounted():
                metrics = sorter_metrics(mplc.propagate_through(task.inputs, masks), task)
            history.record(it, mplc.propagations - cost_start, metrics)

    history.iterations_run = cfg.iterations
    history.propagations_total = mplc.propagations - cost_start
    return masks, history
