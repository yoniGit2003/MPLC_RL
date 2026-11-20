"""Physics of a multi-plane light converter (MPLC).

An MPLC is a stack of phase masks separated by free space. This module simulates
light travelling through it: angular-spectrum propagation between planes, phase
modulation by each mask, and a Fourier lens after the last mask that maps the
field to the output plane.

Fields are complex tensors with space on the last two dimensions, (..., n_px, n_px).
Mask p applies exp(i * mask[p]) to the field arriving at plane p.

Compute is measured in "propagations": one propagation moves all modes across one gap
between planes (or through the Fourier lens). `MPLC.propagations` counts them, so design
methods can be compared at equal cost; evaluation code runs inside `uncounted()`.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class SystemConfig:
    """Physical layout of the MPLC. Defaults describe the paper's 5-plane sorter."""

    n_px: int = 700
    pixel_size: float = 12.5e-6     # m
    wavelength: float = 633e-9      # m
    plane_spacing: float = 50e-3    # m, between consecutive masks
    input_distance: float = 0.0     # m, input plane to first mask
    n_planes: int = 5

    def resized(self, n_px: int) -> "SystemConfig":
        return replace(self, n_px=n_px)


def fft2(x: torch.Tensor) -> torch.Tensor:
    """Unitary 2D FFT over the last two dims, with the zero frequency at the centre."""
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def ifft2(x: torch.Tensor) -> torch.Tensor:
    """Inverse of `fft2`."""
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def transfer_function(cfg: SystemConfig, distance: float) -> torch.Tensor:
    """Angular-spectrum free-space propagator exp(i * kz * distance) on the centred frequency grid."""
    k = 2 * math.pi / cfg.wavelength
    n = torch.linspace(-(cfg.n_px - 1) / 2, (cfg.n_px - 1) / 2, cfg.n_px, dtype=torch.float64)
    k_axis = 2 * math.pi * n / (cfg.n_px * cfg.pixel_size)
    kx, ky = torch.meshgrid(k_axis, k_axis, indexing="xy")

    kz_squared = k**2 - kx**2 - ky**2
    propagating = kz_squared >= 0  # evanescent components (imaginary kz) are discarded
    kz = torch.sqrt(kz_squared.clamp(min=0))
    return torch.exp(1j * kz * distance) * propagating


class MPLC:
    """Forward and backward propagation through a stack of phase masks.

    Naming used throughout:
      "forward fields"  fields[p]  = input modes arriving at plane p, before mask p.
      "backward fields" fields[p]  = fields propagated back from the output, just after mask p.
    """

    def __init__(self, cfg: SystemConfig, device: torch.device, dtype: torch.dtype = torch.complex128):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32

        self._h_forward = transfer_function(cfg, cfg.plane_spacing).to(device, dtype)
        self._h_backward = transfer_function(cfg, -cfg.plane_spacing).to(device, dtype)
        self._h_input = transfer_function(cfg, cfg.input_distance).to(device, dtype)

        self.propagations = 0
        self._counting = True

    @property
    def n_planes(self) -> int:
        return self.cfg.n_planes

    def zero_masks(self) -> torch.Tensor:
        n = self.cfg.n_px
        return torch.zeros((self.n_planes, n, n), device=self.device, dtype=self.real_dtype)

    @contextmanager
    def uncounted(self):
        """Propagations inside this block (e.g. measuring metrics) are not counted as design cost."""
        previous, self._counting = self._counting, False
        try:
            yield
        finally:
            self._counting = previous

    def _count(self) -> None:
        if self._counting:
            self.propagations += 1

    def _propagate(self, field: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        self._count()
        return ifft2(fft2(field) * h)

    def input_to_first_plane(self, inputs: torch.Tensor) -> torch.Tensor:
        return self._propagate(inputs, self._h_input)

    def step_forward(self, field_before_mask: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply `mask`, then propagate on to the next plane."""
        return self._propagate(field_before_mask * torch.exp(1j * mask), self._h_forward)

    def step_backward(self, field_after_mask: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Remove `mask`, then propagate back to the previous plane."""
        return self._propagate(field_after_mask * torch.exp(-1j * mask), self._h_backward)

    def to_output_plane(self, field_before_last_mask: torch.Tensor, last_mask: torch.Tensor) -> torch.Tensor:
        """Apply the last mask, then the Fourier lens, giving the output-plane field psi."""
        self._count()
        return fft2(field_before_last_mask * torch.exp(1j * last_mask))

    def output_to_last_plane(self, output_field: torch.Tensor) -> torch.Tensor:
        """Inverse Fourier lens: output plane back to just after the last mask."""
        self._count()
        return ifft2(output_field)

    def forward_fields(
        self,
        masks: torch.Tensor,
        first_plane_fields: torch.Tensor | None = None,
        cache: torch.Tensor | None = None,
        start: int = 0,
    ) -> torch.Tensor:
        """Compute the forward fields for every plane.

        Full pass: pass `first_plane_fields` (and optionally a buffer `cache` to reuse).
        Partial refresh: pass only `cache`. Planes 0..start are kept and the rest are
        recomputed, which is what is needed after changing mask `start`.
        """
        if first_plane_fields is not None:
            if cache is None:
                cache = torch.empty((self.n_planes, *first_plane_fields.shape), device=self.device, dtype=self.dtype)
            cache[0] = first_plane_fields
            start = 0
        elif cache is None:
            raise ValueError("forward_fields needs either first_plane_fields or an existing cache")

        for p in range(start, self.n_planes - 1):
            cache[p + 1] = self.step_forward(cache[p], masks[p])
        return cache

    def backward_fields(
        self,
        last_plane_fields: torch.Tensor,
        masks: torch.Tensor,
        cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Propagate `last_plane_fields` (just after the last mask) back through the stack."""
        if cache is None:
            cache = torch.empty((self.n_planes, *last_plane_fields.shape), device=self.device, dtype=self.dtype)
        cache[-1] = last_plane_fields
        for p in range(self.n_planes - 1, 0, -1):
            cache[p - 1] = self.step_backward(cache[p], masks[p])
        return cache

    def propagate_through(self, inputs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """Input-plane fields to output-plane fields, without keeping intermediate planes."""
        field = self.input_to_first_plane(inputs)
        for p in range(self.n_planes - 1):
            field = self.step_forward(field, masks[p])
        return self.to_output_plane(field, masks[-1])
