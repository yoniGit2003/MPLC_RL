"""Speckle modes in the authors' standard, and the 78-mode dataset we use.

How the authors made their 55 speckle modes (paper, section on sorting in an arbitrary basis):
the eigenmodes of a step-index multimode fibre are computed, and each speckle mode is a random
complex mixture of them, made orthogonal to the others (Gram-Schmidt). The modes are computed,
not measured.

We extend their set to 78 = 1 + 2 + ... + 12 modes, so the output spots still form a full triangle
(theirs has 10 rows, we add rows 11 and 12):
  1. `lp_modes`: the scalar (LP) eigenmodes of a step-index fibre on the pixel grid.
  2. `extra_speckle_modes`: take the 78 modes of a fibre that holds the authors' speckle almost
     entirely (fitted, see FIBRE_*), remove everything that overlaps the authors' 55, keep the 23
     remaining directions and mix them randomly. The result is orthonormal to the authors' modes
     and to each other.
  3. `extra_targets`: 23 more Gaussian spots and channel discs, copies of the authors' first spot
     moved to the two new rows (the spot spacing is a whole number of pixels, so copies are exact).
  4. `build_total_dataset`: their file + our 23, in their format, modes 1-55 bit for bit theirs.

Everything here is NumPy/SciPy on the CPU; it runs once, in seconds to minutes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.optimize import brentq
from scipy.special import jv, kv

# Variable names of the authors' file, kept in ours.
INPUTS, TARGETS, CHANNELS = "Fibre_speckle_basis", "Gaussian_basis", "Gaussian_Masks"

AUTHORS_MODES = 55          # 10 rows of output spots
TOTAL_MODES = 78            # 12 rows
SPOT_ROW_STEP = 14          # pixels between output rows, and half the spacing of spots in a row
EXTRA_MODES_SEED = 0        # random mixing of our 23 modes

# The fibre our 23 modes come from, fitted to the authors' data (2026-11-25): a step-index fibre with
# a 100 px core radius guiding exactly 78 modes (V = 17.5) holds 99.7% of the power of the authors'
# 55 speckle modes. So the 78 modes together are (almost exactly) the full mode set of this fibre,
# and our 23 are the directions of it that the authors' modes do not use.
FIBRE_CORE_RADIUS_PX = 100.0
FIBRE_V = 17.5


# ---------------------------------------------------------------- fibre modes

def _lp_equation(u: float, w: float, l: int) -> float:
    """Zero when (u, w) is an LP_l mode of a step-index fibre (the eigenvalue equation without poles)."""
    return u * jv(l - 1, u) * kv(l, w) + w * kv(l - 1, w) * jv(l, u)


def lp_mode_parameters(v: float) -> list[tuple[int, float, float]]:
    """All guided LP modes (l, u, w) of a fibre with normalised frequency `v`, lowest order first."""
    found = []
    u_grid = np.linspace(1e-6, v * (1 - 1e-9), 20_000)
    for l in range(0, int(v) + 2):
        w_grid = np.sqrt(v**2 - u_grid**2)
        f = _lp_equation(u_grid, w_grid, l)
        for i in np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]:
            u = brentq(lambda x: _lp_equation(x, np.sqrt(v**2 - x**2), l), u_grid[i], u_grid[i + 1])
            found.append((l, u, np.sqrt(v**2 - u**2)))
    return sorted(found, key=lambda mode: mode[1])


def lp_modes(n_px: int, core_radius_px: float, v: float) -> np.ndarray:
    """Normalised LP modes on an n_px grid, lowest order first; l > 0 modes come as a cos and a sin pair.

    The fibre axis is at pixel (n_px // 2, n_px // 2), where the authors' speckle is centred.
    """
    c = np.arange(n_px) - n_px // 2
    y, x = np.meshgrid(c, c, indexing="ij")
    r = np.hypot(x, y) / core_radius_px
    phi = np.arctan2(y, x)

    modes = []
    for l, u, w in lp_mode_parameters(v):
        with np.errstate(over="ignore", invalid="ignore"):
            radial = np.where(r < 1, jv(l, u * r) / jv(l, u), kv(l, w * np.maximum(r, 1)) / kv(l, w))
        angular = [np.ones_like(phi)] if l == 0 else [np.cos(l * phi), np.sin(l * phi)]
        for a in angular:
            mode = radial * a
            modes.append(mode / np.linalg.norm(mode))
    return np.array(modes)


def captured_power(speckle: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """For each speckle mode, the fraction of its power inside the span of `modes`."""
    basis, _ = np.linalg.qr(modes.reshape(len(modes), -1).T)
    return (np.abs(speckle.reshape(len(speckle), -1) @ basis.conj()) ** 2).sum(axis=1)


# ---------------------------------------------------------------- our extra modes

def _random_unitary_np(n: int, seed: int) -> np.ndarray:
    """A random n x n unitary matrix (uniform, 'Haar'), fully determined by `seed`. NumPy version,
    used only to make our 23 modes; problem instances use the PyTorch one in sorter.py."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    return q * (r.diagonal() / np.abs(r.diagonal()))


def extra_speckle_modes(existing: np.ndarray, candidates: np.ndarray, count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """`count` speckle modes, orthonormal to `existing` and to each other, from the span of `candidates`.

    Removes from the candidates everything inside the span of the existing modes, keeps the
    `count` strongest remaining directions, and mixes them with a random unitary matrix.
    Returns the modes and the strength of every remaining direction (see build_total_dataset).
    """
    shape = existing.shape[1:]
    old, _ = np.linalg.qr(existing.reshape(len(existing), -1).T)        # orthonormal basis of the existing span
    cand = candidates.reshape(len(candidates), -1).T.astype(complex)
    new = cand - old @ (old.conj().T @ cand)                             # the part outside that span
    new = new - old @ (old.conj().T @ new)                               # twice, for machine precision
    directions, strength, _ = np.linalg.svd(new, full_matrices=False)
    kept = directions[:, :count]
    mixed = kept @ _random_unitary_np(count, seed)
    return mixed.T.reshape(count, *shape), strength


def spot_positions(rows: int) -> list[tuple[int, int]]:
    """(row offset, column offset) of every output spot relative to the first one, row by row, left to right.

    Row k (k = 0, 1, ...) has k + 1 spots, SPOT_ROW_STEP pixels below the previous row,
    2 * SPOT_ROW_STEP pixels apart and centred, as in the authors' triangle.
    """
    return [(k * SPOT_ROW_STEP, (2 * j - k) * SPOT_ROW_STEP) for k in range(rows) for j in range(k + 1)]


def extra_targets(targets: np.ndarray, channels: np.ndarray, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Spots and channels for the rows after the authors' last one, as exact copies of their first spot."""
    first_spot, first_channel = targets[0], channels[0]
    new = spot_positions(rows)[len(targets):]
    # Which way the rows grow in the array (+1: towards larger row index), read from the authors' first two spots.
    direction = int(np.sign(_centre(targets[1])[0] - _centre(targets[0])[0]))
    spots = [np.roll(first_spot, (direction * dr, dc), axis=(0, 1)) for dr, dc in new]
    discs = [np.roll(first_channel, (direction * dr, dc), axis=(0, 1)) for dr, dc in new]
    return np.array(spots), np.array(discs)


def _centre(image: np.ndarray) -> tuple[float, float]:
    p = np.abs(image) ** 2
    rows, cols = np.indices(p.shape)
    return (p * rows).sum() / p.sum(), (p * cols).sum() / p.sum()


# ---------------------------------------------------------------- the dataset

def build_total_dataset(authors_path: Path, out_path: Path) -> dict:
    """Write the 78-mode dataset: the authors' 55 modes unchanged, then our 23. Returns check numbers.

    "strength" of each new direction = how much of it lies outside the authors' span (1 = all of it).
    The 23 kept should be near 1 and the ones after much smaller, which shows the fibre holds
    exactly 23 directions beyond the authors' modes.
    """
    data = loadmat(str(authors_path), variable_names=[INPUTS, TARGETS, CHANNELS])
    inputs, targets, channels = data[INPUTS], data[TARGETS], data[CHANNELS]
    extra_count = TOTAL_MODES - AUTHORS_MODES
    rows = 12  # 1 + 2 + ... + 12 = 78 spots

    candidates = lp_modes(inputs.shape[-1], FIBRE_CORE_RADIUS_PX, FIBRE_V)
    if len(candidates) != TOTAL_MODES:
        raise RuntimeError(f"the fibre guides {len(candidates)} modes, expected {TOTAL_MODES}")
    new_inputs, strength = extra_speckle_modes(inputs, candidates, extra_count, EXTRA_MODES_SEED)
    new_targets, new_channels = extra_targets(targets, channels, rows)

    total = {
        INPUTS: np.concatenate([inputs, new_inputs.astype(inputs.dtype)]),
        TARGETS: np.concatenate([targets, new_targets.astype(targets.dtype)]),
        CHANNELS: np.concatenate([channels, new_channels.astype(channels.dtype)]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(out_path), total, do_compression=True)
    return {"kept_strength": strength[:extra_count], "next_strength": strength[extra_count:extra_count + 3]}
