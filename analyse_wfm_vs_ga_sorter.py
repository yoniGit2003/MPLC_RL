"""Figures for a run folder of wfm_vs_ga_sorter.py, built only from its saved .pt files.

    python make_figures.py outputs/<run folder>

wfm_vs_ga_sorter.py calls this at the end of a run; rerun it any time to restyle the plots
without redoing the designs. It writes:
  crosstalk_vs_modes.png   crosstalk and efficiency against the number of modes, per method and
                           plane count, with the paper's Fig. 2 values where it has them
  mode_gallery.png         masks of the largest design, then input, target and each method's output
                           for its first, middle and last mode
  crosstalk_matrix.png     channel-by-mode power matrix (dB) and per-mode bars, largest design
  convergence.png          crosstalk and efficiency against design cost, largest design
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on the cluster; figures are only saved
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import PowerNorm, hsv_to_rgb

# Kupianskyi et al. 2022 (arXiv:2209.11081), Fig. 2(a) and 2(d): average crosstalk in % against the
# number of modes N, 700x700 px, dz = 50 mm, GA with alpha=1, beta=2, gamma=0. Read off the plot by
# eye, so roughly +-1 percentage point; only the text values (M=5, N=55: WFM ~18%, GA ~2%) are exact.
# Efficiency (Fig. 2(b),(e)) is not included: it cannot be read reliably at the available resolution.
PAPER_CROSSTALK_PCT = {
    ("WFM", 3): {3: 0.5, 6: 2, 10: 5, 15: 8, 21: 12, 28: 16, 36: 21, 45: 27, 55: 33},
    ("WFM", 5): {3: 0, 6: 0.5, 10: 1.5, 15: 3, 21: 5, 28: 8, 36: 11, 45: 14, 55: 18},
    ("GA", 3): {3: 0, 6: 0.2, 10: 0.5, 15: 1, 21: 1.5, 28: 2.3, 36: 3, 45: 4, 55: 5.4},
    ("GA", 5): {3: 0, 6: 0.1, 10: 0.2, 15: 0.4, 21: 0.6, 28: 0.9, 36: 1.2, 45: 1.6, 55: 2},
}

METHOD_COLOURS = {"WFM": "tab:blue", "GA": "tab:red"}
PLANE_MARKERS = ["o", "s", "^", "D", "v", "P"]
DPI = 150


def colour(method: str) -> str:
    return METHOD_COLOURS.get(method, "tab:green")


def load_records(folder: Path) -> list[dict]:
    return [torch.load(p, weights_only=True) for p in sorted(folder.glob("*.pt"))]


def reference_records(records: list[dict]) -> dict[str, dict]:
    """Records of the largest design (most modes, then most planes), keyed by method."""
    n = max(r["n_modes"] for r in records)
    m = max(r["n_planes"] for r in records if r["n_modes"] == n)
    return {r["method"]: r for r in records if (r["n_modes"], r["n_planes"]) == (n, m)}


def complex_to_rgb(z: np.ndarray) -> np.ndarray:
    """Brightness = amplitude, hue = phase (the paper's colour convention)."""
    amplitude = np.abs(z) / np.abs(z).max()
    hue = (np.angle(z) + np.pi) / (2 * np.pi)
    return hsv_to_rgb(np.stack([hue, np.ones_like(hue), amplitude], axis=-1))


def intensity_panel(ax, field: np.ndarray, channels: np.ndarray, title: str) -> None:
    intensity = np.abs(field) ** 2
    ax.imshow(intensity / intensity.max(), cmap="inferno", norm=PowerNorm(gamma=0.5, vmin=0, vmax=1))
    ax.contour(channels, levels=[0.5], colors="white", linewidths=0.3)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


# ---------------------------------------------------------------- figures

def crosstalk_vs_modes(records: list[dict], path: Path) -> None:
    methods = sorted({r["method"] for r in records}, key=lambda m: list(METHOD_COLOURS).index(m) if m in METHOD_COLOURS else 99)
    planes = sorted({r["n_planes"] for r in records})
    fig, (ax_c, ax_e) = plt.subplots(1, 2, figsize=(11, 4.2))

    for method in methods:
        for i, m in enumerate(planes):
            runs = sorted((r for r in records if r["method"] == method and r["n_planes"] == m), key=lambda r: r["n_modes"])
            n = [r["n_modes"] for r in runs]
            marker = PLANE_MARKERS[i % len(PLANE_MARKERS)]
            style = dict(color=colour(method), marker=marker, markersize=5)
            ax_c.plot(n, [100 * r["final"]["crosstalk"] for r in runs], "-", label=f"{method}, M={m}", **style)
            ax_e.plot(n, [100 * r["final"]["efficiency"] for r in runs], "-", label=f"{method}, M={m}", **style)

            paper = PAPER_CROSSTALK_PCT.get((method, m))
            if paper:
                pn = sorted(paper)
                ax_c.plot(pn, [paper[k] for k in pn], ":", color=colour(method), marker=marker, markersize=5,
                          markerfacecolor="none", alpha=0.7, label=f"{method}, M={m}, paper (approx.)")

    ax_c.set(xlabel="number of modes N", ylabel="average crosstalk (%)", title="Crosstalk")
    ax_e.set(xlabel="number of modes N", ylabel="average efficiency (%)", title="Efficiency", ylim=(0, 100))
    for ax in (ax_c, ax_e):
        ax.grid(alpha=0.3)
    ax_c.legend(fontsize=7)
    ax_e.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def mode_gallery(reference: dict[str, dict], path: Path) -> None:
    methods = list(reference)
    first = reference[methods[0]]
    gallery = first["gallery"]
    mask_source = reference.get("GA", first)
    masks = mask_source["masks"].numpy()
    n_planes = masks.shape[0]
    n_rows = len(gallery["modes"])
    n_cols = 2 + len(methods)

    fig = plt.figure(figsize=(2.2 * max(n_cols, n_planes), 2.3 * (n_rows + 1)))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, n_rows])

    mask_axes = top.subplots(1, n_planes)
    for p, ax in enumerate(np.atleast_1d(mask_axes)):
        ax.imshow(np.mod(masks[p], 2 * np.pi), cmap="gray", vmin=0, vmax=2 * np.pi)
        ax.set_title(f"plane {p + 1}", fontsize=8)
        ax.axis("off")
    top.suptitle(f"{mask_source['method']} phase masks (0 to 2pi), N={first['n_modes']}, M={first['n_planes']}", fontsize=9)

    channels = gallery["channels"].numpy()
    axes = np.atleast_2d(bottom.subplots(n_rows, n_cols))
    for row, mode in enumerate(gallery["modes"]):
        ax = axes[row, 0]
        ax.imshow(complex_to_rgb(gallery["inputs"][row].numpy()))
        ax.set_title(f"mode {mode}: input", fontsize=8)
        ax.axis("off")
        intensity_panel(axes[row, 1], gallery["targets"][row].numpy(), channels, f"mode {mode}: target")
        for col, method in enumerate(methods, start=2):
            rec = reference[method]
            out = rec["gallery"]["outputs"][row].numpy()
            c = 100 * rec["final"]["crosstalk_per_mode"][mode - 1].item()
            f = 100 * rec["final"]["loc_fidelity_per_mode"][mode - 1].item()
            intensity_panel(axes[row, col], out, channels, f"{method} output\ncrosstalk {c:.1f}%, fidelity {f:.0f}%")
    bottom.suptitle("Input: brightness = amplitude, colour = phase.  Target and outputs: intensity (sqrt scale), "
                    "white = output channels", fontsize=8)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def crosstalk_matrix(reference: dict[str, dict], path: Path) -> None:
    methods = list(reference)
    fig, axes = plt.subplots(3, len(methods), figsize=(5 * len(methods), 10),
                             gridspec_kw={"height_ratios": [3, 1, 1]}, squeeze=False)
    for col, method in enumerate(methods):
        final = reference[method]["final"]
        power = final["power_matrix"].numpy()
        db = 10 * np.log10(np.clip(power / power.sum(axis=0, keepdims=True), 1e-6, None))
        n = power.shape[0]
        modes = np.arange(1, n + 1)

        image = axes[0, col].imshow(db, cmap="viridis", vmin=-35, vmax=0, extent=(0.5, n + 0.5, n + 0.5, 0.5))
        axes[0, col].set(title=f"{method}: power of input mode in each channel (dB)", xlabel="input mode", ylabel="output channel")
        fig.colorbar(image, ax=axes[0, col], fraction=0.046)

        axes[1, col].bar(modes, 100 * final["efficiency_per_mode"].numpy(), color=colour(method))
        axes[1, col].set(ylabel="efficiency (%)", xlim=(0.5, n + 0.5))
        axes[2, col].bar(modes, 100 * final["crosstalk_per_mode"].numpy(), color=colour(method))
        axes[2, col].set(ylabel="crosstalk (%)", xlabel="mode", xlim=(0.5, n + 0.5))
    for row in (1, 2):
        top = max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]:
            ax.set_ylim(0, top)
    first = next(iter(reference.values()))
    fig.suptitle(f"N={first['n_modes']}, M={first['n_planes']}")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def convergence(reference: dict[str, dict], path: Path) -> None:
    fig, (ax_c, ax_e) = plt.subplots(1, 2, figsize=(11, 4))
    for method, rec in reference.items():
        h = rec["history"]
        ax_c.plot(h["propagations"], [100 * c for c in h["crosstalk"]], color=colour(method), label=method)
        ax_e.plot(h["propagations"], [100 * e for e in h["efficiency"]], color=colour(method), label=method)
    ax_c.axhline(5, color="gray", linestyle="--", linewidth=0.8)
    ax_c.set(xlabel="design cost (propagations)", ylabel="average crosstalk (%)", yscale="log", title="Crosstalk during design")
    ax_e.set(xlabel="design cost (propagations)", ylabel="average efficiency (%)", title="Efficiency during design")
    for ax in (ax_c, ax_e):
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    first = next(iter(reference.values()))
    fig.suptitle(f"N={first['n_modes']}, M={first['n_planes']}")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def make_figures(folder: str | Path) -> list[str]:
    folder = Path(folder)
    records = load_records(folder)
    if not records:
        return []
    reference = reference_records(records)
    figures = {
        "crosstalk_vs_modes.png": lambda p: crosstalk_vs_modes(records, p),
        "mode_gallery.png": lambda p: mode_gallery(reference, p),
        "crosstalk_matrix.png": lambda p: crosstalk_matrix(reference, p),
        "convergence.png": lambda p: convergence(reference, p),
    }
    for name, draw in figures.items():
        draw(folder / name)
    return list(figures)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python make_figures.py <run folder>")
    make_figures(sys.argv[1])
