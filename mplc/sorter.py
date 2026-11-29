"""The speckle mode-sorting task: what it is, how it is scored, and how a run is recorded.

Task: map N orthogonal speckle patterns onto N separated Gaussian spots.
  1. Data: `ensure_data` / `load_speckle_sorter` get the 78-mode dataset (the authors' 55 modes
     + our 23, see speckle.py), take its first N modes and pad them to the simulation grid (`SorterTask`).
     `make_instance` then builds new problems of the same size from them (random unitary mixing).
  2. Metrics: `sorter_metrics` / `evaluate_padded` score a set of phase masks.
  3. Trace: `History` records the metrics during a design run so GA and WFM can be compared.

Metrics are fractions in [0, 1]. For input mode n, let P(n -> k) be the power of its
output that lands in channel k.
  crosstalk_n     = 1 - P(n -> n) / sum_k P(n -> k)
  efficiency_n    = P(n -> n), since inputs have unit power
  loc_fidelity_n  = normalised overlap between the output restricted to channel n and the target
Each is averaged over modes for the headline number.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import torch
from scipy.io import loadmat

from .optics import MPLC, SystemConfig
from .speckle import CHANNELS, INPUTS, TARGETS, TOTAL_MODES, build_total_dataset

# ---------------------------------------------------------------- data

BASES_SIZE = 400  # the stored bases are 400x400 px
MAX_MODES = TOTAL_MODES  # 78

# The data we use: Total_speckle_sorter_bases.mat, 78 modes = the authors' 55 (modes 1-55,
# unchanged) + our 23 (modes 56-78), built by mplc/speckle.py. Variables, as in the authors' file:
#   Fibre_speckle_basis  input speckle patterns chi_n   (78, 400, 400) complex
#   Gaussian_basis       target Gaussian spots phi_n    (78, 400, 400) real
#   Gaussian_Masks       binary area of each channel    (78, 400, 400)
# It is built from the authors' file, Speckle_sorter_bases.mat (~158 MB, 55 modes), from the
# authors of the base paper (Kupianskyi, Horsley, Phillips, arXiv:2209.11081):
# https://github.com/structuredlightlab/gradient_ascent_phase_mask_design
# That file is stored with Git LFS there, so the plain raw.githubusercontent.com URL only gives
# a 134-byte pointer; the media.githubusercontent.com URL below serves the real file.
# The authors' repo has no license file, so keep both files out of anything we publish.
DATA_PATH = Path("data/Total_speckle_sorter_bases.mat")
AUTHORS_DATA_PATH = Path("data/Speckle_sorter_bases.mat")
AUTHORS_DATA_URL = (
    "https://media.githubusercontent.com/media/structuredlightlab/"
    "gradient_ascent_phase_mask_design/master/Speckle_sorter_bases.mat"
)
AUTHORS_DATA_SIZE_BYTES = 158_530_777  # used to detect a failed or partial download


def ensure_data(path: str | Path = DATA_PATH) -> Path:
    """Return `path`; if it is missing, build the 78-mode dataset there from the authors' file."""
    path = Path(path)
    if not path.exists():
        build_total_dataset(ensure_authors_data(), path)
    return path


def ensure_authors_data(path: Path = AUTHORS_DATA_PATH) -> Path:
    """Return `path`, downloading the authors' 55-mode file there first if it is missing."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {AUTHORS_DATA_URL}\n  -> {path} (~{AUTHORS_DATA_SIZE_BYTES / 1e6:.0f} MB)")
    urllib.request.urlretrieve(AUTHORS_DATA_URL, tmp)
    if tmp.stat().st_size != AUTHORS_DATA_SIZE_BYTES:
        size = tmp.stat().st_size
        tmp.unlink()
        raise RuntimeError(f"Downloaded {size} bytes, expected {AUTHORS_DATA_SIZE_BYTES}; try again.")
    tmp.rename(path)
    return path


@dataclass
class SorterTask:
    inputs: torch.Tensor     # (N, n, n) complex, input speckle chi_n
    targets: torch.Tensor    # (N, n, n) complex, target Gaussian phi_n at the output plane
    channels: torch.Tensor   # (N, n, n) binary, area of output channel n

    @property
    def n_modes(self) -> int:
        return self.inputs.shape[0]

    @property
    def wrong_channels(self) -> torch.Tensor:
        """For mode n: 1 inside every output channel except channel n, 0 elsewhere."""
        return self.channels.sum(dim=0, keepdim=True) - self.channels

    @property
    def background(self) -> torch.Tensor:
        """1 outside all output channels, 0 inside them."""
        return 1 - self.channels.sum(dim=0)


def _pad_to(x: torch.Tensor, n_px: int) -> torch.Tensor:
    """Zero-pad the last two dims symmetrically up to n_px."""
    extra = n_px - x.shape[-1]
    if extra < 0:
        raise ValueError(f"n_px={n_px} is smaller than the stored bases ({x.shape[-1]} px)")
    before, after = extra // 2, extra - extra // 2
    return torch.nn.functional.pad(x, (before, after, before, after))


def load_speckle_sorter(
    path: str | Path,
    n_modes: int,
    n_px: int,
    device: torch.device,
    dtype: torch.dtype = torch.complex128,
) -> SorterTask:
    if not 1 <= n_modes <= MAX_MODES:
        raise ValueError(f"n_modes must be in [1, {MAX_MODES}], got {n_modes}")
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32

    path = ensure_data(path)
    data = loadmat(str(path), variable_names=[INPUTS, TARGETS, CHANNELS])

    def prepare(key: str, out_dtype: torch.dtype) -> torch.Tensor:
        t = torch.from_numpy(data[key][:n_modes]).to(out_dtype)  # the first n_modes modes and their spots
        return _pad_to(t, n_px).to(device)

    return SorterTask(
        inputs=prepare(INPUTS, dtype),
        targets=prepare(TARGETS, dtype),
        channels=prepare(CHANNELS, real_dtype),
    )


def random_unitary(n: int, seed: int) -> torch.Tensor:
    """A random n x n unitary matrix, fully determined by `seed`."""
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(n, n, dtype=torch.complex128, generator=generator)
    q, r = torch.linalg.qr(gaussian)
    # QR leaves a phase ambiguity per column; fixing it makes q uniformly ("Haar") random.
    return q * (r.diagonal() / r.diagonal().abs())


def make_instance(task: SorterTask, seed: int) -> SorterTask:
    """A new sorting problem of the same size and difficulty, built from `task`.

    Each new input mode is a random combination of the original modes, using a random
    unitary matrix. A unitary mix of orthonormal modes is again orthonormal, and a random
    mix of speckles is again speckle. The targets and channels stay the same, so the only
    thing that changes is which input pattern has to go to which spot.
    """
    unitary = random_unitary(task.n_modes, seed).to(device=task.inputs.device)
    mixed = torch.einsum("kn,nyx->kyx", unitary.to(task.inputs.dtype), task.inputs)
    return SorterTask(inputs=mixed, targets=task.targets, channels=task.channels)


def problem(base: SorterTask, seed: int) -> SorterTask:
    """The problem with this seed: 0 is the authors' original set of modes; other seeds mix it (make_instance)."""
    return base if seed == 0 else make_instance(base, seed)


# ---------------------------------------------------------------- metrics

@dataclass
class SorterMetrics:
    crosstalk: float
    efficiency: float
    loc_fidelity: float
    crosstalk_per_mode: torch.Tensor
    efficiency_per_mode: torch.Tensor
    loc_fidelity_per_mode: torch.Tensor
    power_matrix: torch.Tensor  # [k, n] = power of input n landing in channel k


@torch.no_grad()
def sorter_metrics(psi: torch.Tensor, task: SorterTask) -> SorterMetrics:
    """Metrics for output-plane fields `psi` of shape (N, n, n)."""
    power = torch.einsum("kyx,nyx->kn", task.channels, psi.abs() ** 2)
    on_target = power.diagonal()
    crosstalk = 1 - on_target / power.sum(dim=0)

    in_channel = psi * task.channels
    overlap = (in_channel.conj() * task.targets).sum(dim=(-2, -1)).abs() ** 2
    norm = (in_channel.abs() ** 2).sum(dim=(-2, -1)) * (task.targets.abs() ** 2).sum(dim=(-2, -1))
    loc_fidelity = overlap / norm

    return SorterMetrics(
        crosstalk=crosstalk.mean().item(),
        efficiency=on_target.mean().item(),
        loc_fidelity=loc_fidelity.mean().item(),
        crosstalk_per_mode=crosstalk.cpu(),
        efficiency_per_mode=on_target.cpu(),
        loc_fidelity_per_mode=loc_fidelity.cpu(),
        power_matrix=power.cpu(),
    )


@lru_cache(maxsize=4)
def _padded_simulator(cfg: SystemConfig, device: torch.device, dtype: torch.dtype) -> MPLC:
    """The larger simulator used by `evaluate_padded`, built once per setup and then reused."""
    return MPLC(cfg, device, dtype)


@torch.no_grad()
def evaluate_padded(mplc: MPLC, masks: torch.Tensor, task: SorterTask, pad: int = 200) -> SorterMetrics:
    """Evaluate masks on a larger grid so FFT wrap-around cannot flatter the result."""
    return sorter_metrics(propagate_padded(mplc, masks, task, pad), task)


@torch.no_grad()
def propagate_padded(mplc: MPLC, masks: torch.Tensor, task: SorterTask, pad: int = 200) -> torch.Tensor:
    """Output-plane fields of all input modes, without FFT wrap-around.

    FFT propagation is periodic: light leaving one edge of the grid re-enters from the
    opposite edge. Zero-padding the fields and masks by `pad` pixels per side removes
    that, and the field is cropped back before the Fourier lens.
    """
    n = mplc.cfg.n_px
    wide = _padded_simulator(mplc.cfg.resized(n + 2 * pad), mplc.device, mplc.dtype)

    field = _pad_to(mplc.input_to_first_plane(task.inputs), n + 2 * pad)
    wide_masks = _pad_to(masks, n + 2 * pad)
    for p in range(wide.n_planes - 1):
        field = wide.step_forward(field, wide_masks[p])

    field = field[..., pad:pad + n, pad:pad + n]  # crop first: the Fourier lens rescales the field if the grid size differs
    psi = mplc.to_output_plane(field, masks[-1])
    return psi


# ---------------------------------------------------------------- trace

@dataclass
class History:
    """Metrics recorded every few iterations of a design run.

    `propagations` is the design cost spent up to that point (see `optics.py`).
    `iterations_run` / `propagations_total` describe the whole run, including early stopping.
    """
    iteration: list[int] = field(default_factory=list)
    propagations: list[int] = field(default_factory=list)
    crosstalk: list[float] = field(default_factory=list)
    efficiency: list[float] = field(default_factory=list)
    loc_fidelity: list[float] = field(default_factory=list)
    iterations_run: int = 0
    propagations_total: int = 0

    def record(self, iteration: int, propagations: int, m: SorterMetrics) -> None:
        self.iteration.append(iteration)
        self.propagations.append(propagations)
        self.crosstalk.append(m.crosstalk)
        self.efficiency.append(m.efficiency)
        self.loc_fidelity.append(m.loc_fidelity)

    def propagations_to_reach(self, crosstalk: float) -> int | None:
        """Cost of the first recorded point with crosstalk <= `crosstalk`, or None if never reached."""
        for p, c in zip(self.propagations, self.crosstalk):
            if c <= crosstalk:
                return p
        return None

    def as_dict(self) -> dict:
        return dict(self.__dict__)
