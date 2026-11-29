"""Vanilla gradient descent (GD): a further baseline next to the authors' GA and WFM.

What "vanilla" means here: the same objective as GA (alpha, beta, gamma; see ga_stepper.objective_gradient),
but none of GA's tricks. Every iteration takes one forward and one backward pass and moves ALL masks at once
by the full gradient through Adam, the usual optimiser of "train the masks like a neural network" work
(Zhu et al., arXiv:2304.06042). GA, by contrast, updates the masks one after another, recomputes the gradient
after each, moves every pixel by a fixed step in the direction of the gradient's sign, and re-weights the
modes to even out their efficiency.

Design cost: one iteration is n_planes forward and n_planes backward propagations (10 for 5 planes, against
30 for a GA iteration), so at equal design cost GD gets 3x more iterations. Starting costs one propagation
(input to the first mask). With default settings the gradient is exactly the one GA uses for its last mask.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .ga_stepper import GASettings, objective_gradient
from .optics import MPLC
from .sorter import SorterTask


@dataclass
class GDConfig:
    learning_rate: float = 0.03      # Adam step, radians; chosen on development problems (experiments/tune_baselines.py)
    alpha: float = 1.0
    beta: float = 2.0
    gamma: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8


def gd_propagations_per_iteration(n_planes: int) -> int:
    """Forward: n_planes - 1 gaps and the lens; backward: the lens and n_planes - 1 gaps."""
    return 2 * n_planes


class GDStepper:
    """Vanilla GD that runs in chunks: stepper = GDStepper(mplc, task, cfg); stepper.run(75); ..."""

    def __init__(self, mplc: MPLC, task: SorterTask, cfg: GDConfig):
        self.mplc, self.task, self.cfg = mplc, task, cfg
        self.settings = GASettings(alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma)
        self.masks = mplc.zero_masks()
        self.iteration = 0
        self._cost_start = mplc.propagations
        self._first_plane = mplc.input_to_first_plane(task.inputs)   # never changes
        self._fields = None
        self._adam_m = torch.zeros_like(self.masks)
        self._adam_v = torch.zeros_like(self.masks)

    @property
    def propagations(self) -> int:
        return self.mplc.propagations - self._cost_start

    @torch.no_grad()
    def run(self, n_iterations: int) -> None:
        mplc, cfg, masks = self.mplc, self.cfg, self.masks
        for _ in range(n_iterations):
            self.iteration += 1
            # Forward: the input fields arriving at every mask, then the output.
            self._fields = mplc.forward_fields(masks, first_plane_fields=self._first_plane, cache=self._fields)
            psi = mplc.to_output_plane(self._fields[-1], masks[-1])
            # Backward: the objective's derivative, carried back mask by mask; the gradient of every mask
            # from the same pass (as in GA's formula, with equal weights for all modes).
            back = mplc.output_to_last_plane(objective_gradient(psi, self.task, self.settings))
            ascent = torch.empty_like(masks)
            for m in range(mplc.n_planes - 1, -1, -1):
                ascent[m] = torch.imag(torch.exp(1j * masks[m]) * (self._fields[m] * back.conj()).sum(dim=0))
                if m > 0:
                    back = mplc.step_backward(back, masks[m])
            # Adam, moving along `ascent` (the direction GA takes the sign of).
            self._adam_m.mul_(cfg.adam_beta1).add_(ascent, alpha=1 - cfg.adam_beta1)
            self._adam_v.mul_(cfg.adam_beta2).addcmul_(ascent, ascent, value=1 - cfg.adam_beta2)
            m_hat = self._adam_m / (1 - cfg.adam_beta1 ** self.iteration)
            v_hat = self._adam_v / (1 - cfg.adam_beta2 ** self.iteration)
            masks += cfg.learning_rate * m_hat / (v_hat.sqrt() + cfg.adam_eps)
