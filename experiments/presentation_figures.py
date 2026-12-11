"""The two figures shown to the supervisor, made from the saved designs (no simulation).

  goal_crosstalk_vs_light.png    crosstalk against efficiency on the test problems (medians, and every problem
                                 faint): GA's dial (constant beta), plain GA, the goal box (less crosstalk and
                                 more light than plain GA), the given RL runs, vanilla GD and WFM
  what_the_controller_does.png   one controller during a design against plain GA: crosstalk, efficiency, the
                                 WFM sweeps it chose, and its beta, gamma and step size (written into its folder)

    python -m experiments.presentation_figures outputs/baselines/55modes_5masks \\
        --run "RL, job 1355=outputs/rl_crosstalk_55modes_5masks" \\
        --run "RL, job 1824=outputs/rl_below_curve_55modes_5masks_beta-max64" \\
        --run "RL, job 1987=outputs/rl_crosstalk_keep_efficiency_55modes_5masks_beta-max64_fine_tuned" \\
        --behaviour outputs/rl_crosstalk_keep_efficiency_55modes_5masks_beta-max64_fine_tuned \\
        --out outputs/comparison/55modes_5masks

Labels are short on purpose; how to read the figures is said in words beside them, not on them.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.compare_methods import TUNED, Method, common_problems, load_methods, method

INK, INK2, GREY = "#191919", "#666666", "#9a9a9a"
RUN_STYLES = [("#257de0", "s", (8, -20)), ("#f47230", "o", (0, 14)), ("#d6336c", "D", (34, -12)),
              ("#1baf7a", "^", (0, 14))]   # colour, marker, label offset per run
BETA = "β"
DIAL_MAX = 5.0             # the dial is drawn up to this beta; above it the light falls off the axes


def tidy(ax) -> None:
    ax.grid(color="#efefef", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")


def points(m: Method, seeds: list[int]) -> list[tuple[float, float]]:
    """(efficiency %, crosstalk %) of each test design."""
    return [(100 * m.designs[s]["final"]["efficiency"], 100 * m.designs[s]["final"]["crosstalk"]) for s in seeds]


def median(pts: list[tuple[float, float]]) -> tuple[float, float]:
    return statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts)


def plot_goal(methods: list[Method], runs: list[tuple[str, Method]], path: Path) -> None:
    ga, gd, wfm = method(methods, "ga"), method(methods, "gd"), method(methods, "wfm")
    dial = sorted((m for m in methods if m.key == TUNED and m.beta <= DIAL_MAX), key=lambda m: m.beta)
    used = [ga, *dial, *(m for _, m in runs), *(m for m in (gd, wfm) if m)]
    seeds = common_problems(used)

    fig, ax = plt.subplots(figsize=(7.5, 5.6), dpi=170)
    gx, gy = median(points(ga, seeds))
    ax.add_patch(plt.Rectangle((gx, 1.3), 14.6 - gx, gy - 1.3, color="#cce3fd", alpha=0.6, lw=0, zorder=0))
    ax.text(14.53, 1.34, "Goal", ha="right", va="bottom", fontsize=11, color="#1b64be", fontweight="bold")

    line = sorted([(m.beta, *median(points(m, seeds))) for m in dial] + [(2.0, gx, gy)])
    betas, cx, cy = zip(*line)
    ax.plot(cx, cy, color=GREY, lw=2, zorder=2)
    ax.scatter(cx, cy, s=18, color=GREY, zorder=3, edgecolor="white", linewidth=0.8)
    for b, x, y in line:
        if b in (0.5, 1):
            ax.annotate(f"{BETA}={b:g}", (x, y), xytext=(7, -3), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.annotate(f"{BETA}={betas[-1]:g}", (cx[-1], cy[-1]), xytext=(-6, -14), textcoords="offset points", ha="right",
                fontsize=8.5, color=INK2)
    middle = min(range(len(line)), key=lambda i: abs(line[i][0] - 1))   # the label points at beta 1
    ax.annotate(f"GA, fixed {BETA}", (cx[middle], cy[middle]), xytext=(-75, 18), textcoords="offset points", fontsize=10,
                color=INK2, arrowprops=dict(arrowstyle="-", color="#b0b0b0", lw=1))

    ax.scatter([gx], [gy], marker="*", s=300, color=INK, zorder=6, edgecolor="white", linewidth=1.5)
    ax.annotate(f"Plain GA ({BETA}=2)", (gx, gy), xytext=(-10, 8), textcoords="offset points", ha="right",
                fontsize=10, color=INK, fontweight="bold")

    def show(pts, colour, marker, label, offset):
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=colour, alpha=0.35, marker=marker, lw=0, zorder=4)
        x, y = median(pts)
        ax.scatter([x], [y], s=100, color=colour, marker=marker, zorder=5, edgecolor="white", linewidth=2)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", ha="center", va="center", fontsize=10, color=INK)

    for i, (label, m) in enumerate(runs):
        show(points(m, seeds), *RUN_STYLES[i % len(RUN_STYLES)][:2], label, RUN_STYLES[i % len(RUN_STYLES)][2])
    if gd:
        show(points(gd, seeds), "#6a4ce2", "v", "GD (Adam)", (0, 14))
    if wfm:   # far above the axes: marked at the top edge
        wx, wy = median(points(wfm, seeds))
        ax.annotate("", xy=(wx, 4.15), xytext=(wx, 3.55), arrowprops=dict(arrowstyle="-|>", color="#00b894", lw=2))
        ax.annotate(f"WFM\n{wy:.1f}% crosstalk", (wx, 3.5), ha="center", va="top", fontsize=10, color=INK)

    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set(xlim=(12.1, 14.6), ylim=(1.3, 4.2))
    ax.set_yticks([1.5, 2, 2.5, 3, 3.5, 4], ["1.5", "2.0", "2.5", "3.0", "3.5", "4.0"])
    ticks = np.arange(12.2, 14.61, 0.4)
    ax.set_xticks(ticks, [f"{v:.1f}" for v in ticks])
    ax.set_xlabel("Efficiency (%)", color=INK, fontsize=10.5)
    ax.set_ylabel("Crosstalk (%)", color=INK, fontsize=10.5)
    tidy(ax)
    n_modes, planes = ga.setup["n_modes"], ga.setup["planes"]
    ax.set_title(f"Speckle sorter, {n_modes} modes, {planes} masks", fontsize=11.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_behaviour(rl: Method, ga: Method, label: str, path: Path) -> None:
    seeds = common_problems([rl, ga])
    budget = max(r["trace"]["propagations"][-1] for r in ga.designs.values())
    pink = "#d6336c"
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.2), dpi=170, sharex=True)
    (a_xt, a_beta), (a_eff, a_gamma), (a_sweep, a_step) = axes

    def faint_and_median(ax, x, rows, colour, lw):
        for row in rows:
            ax.plot(x, row, color=colour, lw=0.6, alpha=0.18)
        ax.plot(x, np.median(rows, 0), color=colour, lw=lw)

    for ax, key, limits, ylabel in [(a_xt, "crosstalk", (1.8, 3.6), "Crosstalk (%)"),
                                    (a_eff, "efficiency", (10.5, 13.6), "Efficiency (%)")]:
        for m, colour, lw in [(ga, INK, 1.8), (rl, pink, 2.2)]:
            x = np.array(m.designs[seeds[0]]["trace"]["propagations"]) / budget * 100
            faint_and_median(ax, x, np.array([m.designs[s]["trace"][key] for s in seeds]) * 100, colour, lw)
        ax.set_ylim(*limits)
        ax.set_ylabel(ylabel)
    a_xt.text(99, 2.12, "plain GA", ha="right", va="bottom", color=INK, fontsize=9.5)
    a_xt.text(99, 1.86, label, ha="right", va="bottom", color=pink, fontsize=9.5, fontweight="bold")

    settings = [rl.designs[s]["settings"] for s in seeds]
    x = np.array(settings[0]["budget_used"]) * 100
    sweeps = np.mean([[p == "wfm_sweep" for p in st["perturbation"]] for st in settings], 0)
    a_sweep.bar(x, sweeps * 100, width=1.4, color=pink, alpha=0.8)
    a_sweep.set(ylim=(0, 100), ylabel="WFM sweep chosen\n(% of problems)")
    for ax, key, authors, ylabel, limits in [(a_beta, "beta", 2.0, BETA, (0.5, 4)), (a_gamma, "gamma", 0.0, "γ", (-0.45, 0.35)),
                                             (a_step, "step_scale", 1.0, "Step size (× authors')", (0, 6))]:
        faint_and_median(ax, x, np.array([st[key] for st in settings], dtype=float), pink, 2.2)
        ax.axhline(authors, color=INK, lw=1.8)
        ax.set(ylim=limits, ylabel=ylabel)

    for ax in axes.flat:
        ax.set_xlim(0, 100)
        tidy(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Design budget used (%)")
    fig.suptitle(f"{label}: the controller during a design ({len(seeds)} test problems)", x=0.01, ha="left",
                 fontsize=11.5, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("baselines", type=Path, help="the baselines folder of this size (GA's dial, vanilla GD)")
    p.add_argument("--run", action="append", default=[], metavar="LABEL=FOLDER", help="an RL run and its label; repeatable")
    p.add_argument("--behaviour", type=Path, default=None, help="the RL run whose controller is drawn during a design")
    p.add_argument("--out", type=Path, required=True, help="where the goal figure goes")
    args = p.parse_args()
    runs = [(label, Path(folder)) for label, folder in (r.split("=", 1) for r in args.run)]
    folders = [folder for _, folder in runs] + [args.baselines]
    methods = load_methods(folders)
    by_folder = {m.folder: m for m in methods if m.key == "rl"}
    plot_goal(methods, [(label, by_folder[folder]) for label, folder in runs], args.out / "goal_crosstalk_vs_light.png")
    if args.behaviour:
        label = next((lab for lab, folder in runs if folder == args.behaviour), "RL")
        plot_behaviour(by_folder[args.behaviour], method(methods, "ga"), label,
                       args.behaviour / "what_the_controller_does.png")


if __name__ == "__main__":
    main()
