"""Figures of the progress report (report/progress_report.pdf), from the saved designs; CPU, ~2 min.

    python -m report.make_figures

fig_device.png      one input mode, the 5 masks of the RL design, the output of all modes (problem 0)
fig_tradeoff.png    final crosstalk against efficiency: GA's beta dial, plain GA, the goal region, the RL runs
fig_controller.png  beta, crosstalk and efficiency during a design (medians over the test problems)
fig_matrices.png    where each mode's light goes, WFM / plain GA / RL (problem 0)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mplc.optics import SystemConfig, MPLC
from mplc.sorter import DATA_PATH, load_speckle_sorter, propagate_padded, sorter_metrics
from mplc.run_log import complex_to_rgb

OUT = Path(__file__).parent
BASE = Path("outputs/baselines/55modes_5masks")
RL_FT = Path("outputs/rl_crosstalk_keep_efficiency_55modes_5masks_beta-max64_fine_tuned")   # jobs 1987 + 2119
RL_BC = Path("outputs/rl_below_curve_55modes_5masks_beta-max64")                            # job 1824
SEEDS = [0] + list(range(200, 210))
DIAL = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5]
C_GA, C_BC, C_FT, C_GD, C_DIAL = "black", "#d95f02", "#1b6ca8", "#7a7a7a", "#9a9a9a"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "legend.frameon": False, "savefig.dpi": 300, "lines.linewidth": 1.2,
})


def load(path):
    return torch.load(path, weights_only=True)


def finals(folder, kind):
    return [load(folder / f"test_{kind}_seed{s}.pt")["final"] for s in SEEDS]


def med(fs, key):
    return 100 * float(np.median([f[key] for f in fs]))


def fig_tradeoff():
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    dial = []
    for b in DIAL:
        fs = finals(RL_FT, "ga") if b == 2 else finals(BASE, f"tuned-ga-b{b:g}")
        dial.append((b, med(fs, "efficiency"), med(fs, "crosstalk")))
    _, e, x = zip(*dial)
    ax.plot(e, x, "-o", color=C_DIAL, ms=2.5, lw=1, zorder=1, label=r"GA, fixed $\beta$")
    for b, ei, xi in dial:
        if b in (0.5, 1, 5):
            ax.annotate(rf"$\beta={b:g}$", (ei, xi), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color="#555555", va="center")
    ga_e, ga_x = dial[DIAL.index(2)][1:]
    ax.fill_between([ga_e, 14.0], 1.2, ga_x, color="#dbe9f6", lw=0, zorder=0)
    ax.text(13.92, 1.42, "goal", ha="right", fontsize=8, color="#1b6ca8")
    for folder, kind, col, mk, lab in [(BASE, "gd", C_GD, "v", "vanilla GD"),
                                       (RL_BC, "rl", C_BC, "o", "RL, job 1824"),
                                       (RL_FT, "rl", C_FT, "D", "RL, job 2119")]:
        fs = finals(folder, kind)
        ax.scatter([100 * f["efficiency"] for f in fs], [100 * f["crosstalk"] for f in fs],
                   s=5, color=col, alpha=0.3, lw=0, zorder=2)
        ax.scatter(med(fs, "efficiency"), med(fs, "crosstalk"), s=22, color=col, marker=mk, zorder=3,
                   edgecolor="white", lw=0.5, label=lab)
    ax.scatter(ga_e, ga_x, s=55, marker="*", color=C_GA, zorder=4, edgecolor="white", lw=0.5,
               label=r"plain GA ($\beta=2$)")
    ax.set_xlim(12.1, 14.0)
    ax.set_ylim(1.4, 4.0)
    ax.set_xlabel("efficiency (%)")
    ax.set_ylabel("crosstalk (%)")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_tradeoff.png")
    plt.close(fig)
    return dial


def fig_controller():
    def designs(folder, kind):
        return [load(folder / f"test_{kind}_seed{s}.pt") for s in SEEDS]

    def trace(rs, key):
        x = np.asarray(rs[0]["trace"]["propagations"], float)
        y = np.median([np.interp(x, r["trace"]["propagations"], r["trace"][key]) for r in rs], 0)
        return 100 * x / x[-1], 100 * y

    def setting(rs, key):
        return 100 * np.asarray(rs[0]["settings"]["budget_used"]), np.median([r["settings"][key] for r in rs], 0)

    runs = [(designs(RL_FT, "ga"), C_GA, "plain GA"), (designs(RL_BC, "rl"), C_BC, "RL, job 1824"),
            (designs(RL_FT, "rl"), C_FT, "RL, job 2119")]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.1))
    ax[0].axhline(2, color=C_GA)
    for rs, col, _ in runs[1:]:
        ax[0].plot(*setting(rs, "beta"), color=col)
    ax[0].set_ylabel(r"$\beta$")
    ax[0].set_ylim(0, 4)
    for k, (key, lab, lim) in enumerate([("crosstalk", "crosstalk (%)", (1.8, 4.5)),
                                         ("efficiency", "efficiency (%)", (11.0, 13.8))]):
        for rs, col, name in runs:
            ax[k + 1].plot(*trace(rs, key), color=col, label=name)
        ax[k + 1].set_ylabel(lab)
        ax[k + 1].set_ylim(*lim)
    ax[2].legend(loc="lower right")
    for a, letter in zip(ax, "abc"):
        a.set_xlim(0, 100)
        a.set_xlabel("design budget used (%)")
        a.text(-0.3, 1.0, f"({letter})", transform=a.transAxes, va="top")
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(OUT / "fig_controller.png")
    plt.close(fig)


def fig_device_and_matrices():
    cfg = SystemConfig()
    task = load_speckle_sorter(DATA_PATH, 55, cfg.n_px, torch.device("cpu"), torch.complex64)
    mplc = MPLC(cfg, torch.device("cpu"), torch.complex64)
    masks = load(RL_FT / "test_rl_seed0.pt")["masks"].to(torch.float32)
    c = cfg.n_px // 2
    crop = lambda a, h: a[..., c - h:c + h, c - h:c + h]

    psi = propagate_padded(mplc, masks, task)
    fig, ax = plt.subplots(1, 7, figsize=(7.0, 1.25))
    ax[0].imshow(complex_to_rgb(crop(task.inputs[0], 110).numpy()))
    ax[0].set_title("input")
    for p in range(5):
        ax[p + 1].imshow(np.mod(crop(masks[p], 115).numpy(), 2 * np.pi), cmap="twilight", vmin=0, vmax=2 * np.pi)
        ax[p + 1].set_title(f"mask {p + 1}")
    ax[6].imshow(crop((psi.abs() ** 2).sum(0), 230).numpy() ** 0.5, cmap="inferno")
    ax[6].set_title("output, all modes")
    for a in ax:
        a.axis("off")
    fig.tight_layout(pad=0.2, w_pad=0.3)
    fig.savefig(OUT / "fig_device.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    designs = [("WFM", load(RL_FT / "test_wfm_seed0.pt")["masks"]), ("plain GA", load(RL_FT / "test_ga_seed0.pt")["masks"]),
               ("RL, job 2119", masks)]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for a, (name, m) in zip(ax, designs):
        met = sorter_metrics(propagate_padded(mplc, m.to(torch.float32), task), task)
        power = met.power_matrix.numpy()
        power = power / power.sum(0, keepdims=True)
        im = a.imshow(10 * np.log10(power + 1e-12), cmap="magma", vmin=-35, vmax=0)
        a.set_title(f"{name}\ncrosstalk {100 * met.crosstalk:.2f}%, efficiency {100 * met.efficiency:.1f}%")
        a.set_xlabel("input mode")
        a.set_xticks([1, 28, 55], ["1", "28", "55"])
        a.set_yticks([1, 28, 55], ["1", "28", "55"])
    ax[0].set_ylabel("output channel")
    fig.tight_layout(pad=0.3)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.015)
    cb.set_label("power (dB)")
    fig.savefig(OUT / "fig_matrices.png")
    plt.close(fig)


if __name__ == "__main__":
    for b, e, x in fig_tradeoff():
        print(f"beta {b:5g}: efficiency {e:.2f}%  crosstalk {x:.3f}%")
    fig_controller()
    fig_device_and_matrices()
