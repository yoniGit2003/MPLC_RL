"""Small helpers shared by the experiment scripts: the run folder, the git commit, the
plain-text tables of run.log, and the colour picture of a complex field.

A run writes everything into one folder named for what the run is, outputs/<run name>/,
and describes itself in a fixed-structure run.log (sections like [run], [results]).
"""
from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import hsv_to_rgb


def git_commit() -> str:
    """Commit of the code. On the cluster there is no .git, so the job passes it in GIT_COMMIT."""
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def run_folder(root: Path, name: str) -> Path:
    """outputs/<name>/, created if it does not exist yet.

    A run is named for what it is, not for when it happened: "rl_crosstalk_55modes_5masks", not a
    timestamp. When it happened, on which host and under which Slurm job id is recorded in run.log,
    which is where you look anyway. Running the same thing again therefore lands in the same folder
    and continues it, because every script skips the work whose file is already there.
    """
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def synchronize(device: torch.device) -> None:
    """Wait for the GPU to finish, so wall-clock times are real."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def pct(x: float) -> str:
    """A fraction as a percentage with 3 decimals."""
    return f"{100 * x:.3f}"


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Aligned text table: first column left-aligned, the others right-aligned."""
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]

    def line(values: list[str]) -> str:
        return "  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(values, widths))).rstrip()

    return [line(headers)] + [line(r) for r in rows]


def key_values(pairs: dict) -> list[str]:
    """Aligned `key  value` lines."""
    width = max(len(k) for k in pairs)
    return [f"{k.ljust(width)}  {v}" for k, v in pairs.items()]


def complex_to_rgb(z: np.ndarray) -> np.ndarray:
    """A complex field as a picture: brightness = amplitude, hue = phase (the paper's colour convention)."""
    amplitude = np.abs(z) / np.abs(z).max()
    hue = (np.angle(z) + np.pi) / (2 * np.pi)
    return hsv_to_rgb(np.stack([hue, np.ones_like(hue), amplitude], axis=-1))
