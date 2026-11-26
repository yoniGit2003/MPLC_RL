"""Analyse finished RL-controller runs (train_rl_controller.py) side by side, against plain GA and WFM.

    python analyse_rl_runs.py outputs/<run 1> [outputs/<run 2> ...]
    python analyse_rl_runs.py outputs/<run> --problem 203      # problem pictures for test problem 203 (default 0)

Every run is judged the same way (rl/ga_comparison.py): its margins over plain GA on the same test problem in
crosstalk, efficiency, worst-mode crosstalk and speed. The score is the smallest margin; >= 0 means at least as
good as GA on all four. Runs made before the margins existed (job 1355) are scored the same way. Plain GA and
WFM come from the first run: all runs use the same test problems, and GA and WFM do not depend on the run.
The problem pictures are recomputed from the saved masks on this PC's CPU (about a minute).

Writes outputs/rl_comparison_<date_time>/:
  analysis.log               every number: the runs, per-problem results and margins, the answer per run, behaviour
  answer_margins.png         THE answer: each run's margin over GA on every metric, per test problem
  final_metrics.png          final crosstalk, efficiency and worst-mode crosstalk per problem: WFM, GA, each run
  trends_during_design.png   crosstalk and efficiency against design cost (median and spread over the problems),
                             and each run's lead over GA along the design
  training_progress.png      the runs' learning curves side by side
  controller_behaviour.png   what each trained controller does during a design
  problem_overview.png       the problem: all input speckle modes and the output spots
  masks_compared.png         the masks of WFM, GA and each run, and where each run's masks differ from GA's
  outputs_compared.png       input, target and each method's output (dB, so leaked light is visible), three modes
  crosstalk_matrices.png     power of each mode in each channel (dB) per method; per-mode crosstalk and efficiency
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from make_figures import complex_to_rgb
from mplc.optics import MPLC, SystemConfig
from mplc.run_log import key_values, now, pct, run_folder, table
from mplc.sorter import BASES_SIZE, DATA_PATH, load_speckle_sorter, propagate_padded, sorter_metrics
from rl.env import PERTURBATIONS
from rl.ga_comparison import METRICS, complete_trace, margins_against, score, summary_table, verdict
from rl.parallel import problem

LABELS = {"beat_ga": "RL (beat GA)", "crosstalk": "RL (crosstalk)"}
COLOURS = {"WFM": "tab:green", "GA": "tab:red"}
RUN_COLOURS = ["tab:blue", "tab:purple", "tab:orange", "tab:brown"]
INTERVENTIONS = PERTURBATIONS[1:]


@dataclass
class Run:
    folder: Path
    label: str
    colour: str
    args: dict
    state: dict
    test: dict          # seed -> method ("wfm", "ga", "rl") -> record
    best_round: int | None


def load_run(folder: Path, index: int, taken: set[str]) -> Run:
    state = torch.load(folder / "checkpoint.pt", weights_only=True)["state"]
    args = {"reward": "crosstalk", **state["args"]}   # runs before --reward existed trained on crosstalk
    test = {}
    for path in folder.glob("test_*_seed*.pt"):
        _, method, seed = path.stem.split("_")
        test.setdefault(int(seed.removeprefix("seed")), {})[method] = torch.load(path, weights_only=True)
    best = folder / "policy_best.pt"
    label = LABELS[args["reward"]]
    if label in taken:
        label += f" [{folder.name.rsplit('_', 1)[-1]}]"
    return Run(folder, label, RUN_COLOURS[index % len(RUN_COLOURS)], args, state, test,
               torch.load(best, weights_only=True)["round"] if best.exists() else None)


def common_problems(runs: list[Run]) -> list[int]:
    """Test problems with WFM and GA in the first run and an RL design in every run."""
    first = runs[0].test
    return sorted(s for s in first if {"wfm", "ga"} <= first[s].keys() and all("rl" in r.test.get(s, {}) for r in runs))


def designs(runs: list[Run], seed: int) -> list[tuple[str, str, dict]]:
    """(label, colour, record) of every method on one test problem: WFM, GA, then each run."""
    first = runs[0].test[seed]
    return ([("WFM", COLOURS["WFM"], first["wfm"]), ("GA", COLOURS["GA"], first["ga"])]
            + [(r.label, r.colour, r.test[seed]["rl"]) for r in runs])


def ga_validation_crosstalk(state: dict) -> float | None:
    if state.get("validation_ga"):
        return float(np.mean([t["crosstalk"][-1] for t in state["validation_ga"].values()]))
    if state.get("validation_baseline"):   # runs before 2026-11-26
        return float(np.mean(state["validation_baseline"]))
    return None


def crop(x: np.ndarray, size: int = BASES_SIZE) -> np.ndarray:
    start = (x.shape[-1] - size) // 2
    return x[..., start:start + size, start:start + size]


# ---------------------------------------------------------------- log

def write_log(path: Path, runs: list[Run], seeds: list[int], problem_seed: int, recomputed: dict | None) -> None:
    lines = ["RL RUNS ANALYSIS", ""] + key_values({"written": now(), "test_problems": " ".join(map(str, seeds))}) + [""]

    rows = [[r.label, r.folder.name, r.args["reward"], str(r.state["round"]), str(r.state["train_episodes"]),
             "" if r.best_round is None else str(r.best_round), str(sum("rl" in t for t in r.test.values()))] for r in runs]
    lines += ["[runs]"] + table(["run", "folder", "reward", "rounds", "training_episodes", "best_policy_round", "test_problems"], rows) + [""]

    rows = []
    for seed in seeds:
        ga = runs[0].test[seed]["ga"]
        for label, _, rec in designs(runs, seed):
            f = rec["final"]
            m = margins_against(rec, ga) if label not in ("WFM", "GA") else None
            rows.append([str(seed), label, pct(f["crosstalk"]), pct(f["efficiency"]), pct(f["worst_crosstalk"]),
                         pct(f["loc_fidelity"]), str(rec["propagations"])]
                        + ["" if m is None else f"{m[k]:+.4f}" for k in METRICS] + ["" if m is None else f"{score(m):+.4f}"])
    lines += ["[test_problems]  margins: the run over plain GA on the same problem (> 0 better)"]
    lines += table(["seed", "method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "loc_fidelity_pct",
                    "propagations", *[f"margin_{m}" for m in METRICS], "score"], rows) + [""]

    for r in runs:
        per_problem = [margins_against(r.test[s]["rl"], runs[0].test[s]["ga"]) for s in seeds]
        wfm = [r.test[s]["rl"]["final"]["crosstalk"] / runs[0].test[s]["wfm"]["final"]["crosstalk"] for s in seeds]
        lines += [f"[answer]  {r.label}"] + table(*summary_table(per_problem)) + [""] + verdict(per_problem)
        lines += [f"crosstalk / WFM crosstalk: median {np.median(wfm):.3f}", ""]

        designs_rl = [r.test[s]["rl"] for s in seeds]
        decisions = [x for d in designs_rl for x in zip(d["settings"]["beta"], d["settings"]["gamma"], d["settings"]["focus"])]
        behaviour = {f"{p} per design": f"{np.mean([d['interventions'][p] for d in designs_rl]):.2f}" for p in INTERVENTIONS}
        behaviour.update({
            "final step size (x authors')": f"{np.mean([d['settings']['step_scale'][-1] for d in designs_rl]):.3f}",
            "mean beta (authors' 2)": f"{np.mean([b for b, _, _ in decisions]):.3f}",
            "mean gamma (authors' 0)": f"{np.mean([g for _, g, _ in decisions]):+.3f}",
            "share of decisions with focus": f"{np.mean([f >= 0 for _, _, f in decisions]):.3f}",
        })
        lines += [f"[behaviour]  {r.label}, its test designs (deterministic policy)"] + key_values(behaviour) + [""]

    if recomputed:
        rows = [[label, pct(m.crosstalk), pct(m.efficiency), pct(m.crosstalk_per_mode.max().item()), pct(m.loc_fidelity)]
                for label, m in recomputed.items()]
        lines += [f"[problem {problem_seed}]  recomputed from the saved masks (padded); should match [test_problems]"]
        lines += table(["method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "loc_fidelity_pct"], rows) + [""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- results figures

def plot_answer(runs: list[Run], seeds: list[int], path: Path) -> None:
    x = np.arange(len(seeds))
    fig, axes = plt.subplots(len(runs), 1, figsize=(12, 3.8 * len(runs)), squeeze=False)
    for ax, r in zip(axes[:, 0], runs):
        per_problem = [margins_against(r.test[s]["rl"], runs[0].test[s]["ga"]) for s in seeds]
        for j, m in enumerate(METRICS):
            ax.plot(x + (j - 1.5) * 0.15, [p[m] for p in per_problem], "o", label=m)
        ax.plot(x, [score(p) for p in per_problem], "k_", ms=22, mew=2, label="score (smallest)")
        ax.axhline(0, color="grey", lw=1)
        at_least = sum(score(m) >= 0 for m in per_problem)
        ax.set_title(f"{r.label} against plain GA: at least as good on all four metrics in {at_least}/{len(seeds)} problems",
                     fontsize=10)
        ax.set(xticks=x, xticklabels=[str(s) for s in seeds], ylabel="margin over GA (log-ratio)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, ncol=5)
    axes[-1, 0].set_xlabel("test problem (seed)    > 0: better than GA;  all >= 0: at least as good as GA on every metric")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_final_metrics(runs: list[Run], seeds: list[int], path: Path) -> None:
    x = np.arange(len(seeds))
    methods = designs(runs, seeds[0])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for i, (key, title, log) in enumerate([("crosstalk", "Final crosstalk (%)", True), ("efficiency", "Efficiency (%)", False),
                                           ("worst_crosstalk", "Worst-mode crosstalk (%)", True)]):
        for j, (label, colour, _) in enumerate(methods):
            values = [100 * dict((l, rec) for l, _, rec in designs(runs, s))[label]["final"][key] for s in seeds]
            ax[i].plot(x + (j - (len(methods) - 1) / 2) * 0.15, values, "o", color=colour, label=label)
        ax[i].set(title=title, xticks=x, xticklabels=[str(s) for s in seeds], xlabel="test problem (seed)",
                  yscale="log" if log else "linear")
        ax[i].grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def on_grid(trace: dict, key: str, grid: np.ndarray) -> np.ndarray:
    """A trace's values at the design costs `grid` (interpolated in log)."""
    return np.exp(np.interp(grid, trace["propagations"], np.log(trace[key])))


def plot_trends(runs: list[Run], seeds: list[int], path: Path) -> None:
    ga_traces = [complete_trace(runs[0].test[s]["ga"]) for s in seeds]
    grid = np.array(ga_traces[0]["propagations"][1:], dtype=float)   # GA's pauses (the same on every problem)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    curves = [("GA", COLOURS["GA"], ga_traces)] + [(r.label, r.colour, [complete_trace(r.test[s]["rl"]) for s in seeds]) for r in runs]
    for col, (key, unit) in enumerate([("crosstalk", "crosstalk (%)"), ("efficiency", "efficiency (%)")]):
        for label, colour, traces in curves:
            values = 100 * np.array([on_grid(t, key, grid) for t in traces])
            ax[0, col].plot(grid, np.median(values, axis=0), color=colour, label=label)
            ax[0, col].fill_between(grid, *np.percentile(values, [25, 75], axis=0), color=colour, alpha=0.2)
        ax[0, col].set(title=f"Padded {unit} during design (median, 25-75% over problems)", xlabel="design cost (propagations)",
                       ylabel=unit, yscale="log" if key == "crosstalk" else "linear")
        ax[0, col].legend(fontsize=8)
        for label, colour, traces in curves[1:]:
            ga_values = np.array([on_grid(t, key, grid) for t in ga_traces])
            values = np.array([on_grid(t, key, grid) for t in traces])
            lead = np.log(ga_values / values) if key == "crosstalk" else np.log(values / ga_values)
            for row in lead:
                ax[1, col].plot(grid, row, color=colour, alpha=0.15, lw=0.8)
            ax[1, col].plot(grid, np.median(lead, axis=0), color=colour, lw=2, label=f"{label} (median)")
        ax[1, col].axhline(0, color=COLOURS["GA"], ls="--", lw=1, label="GA")
        ax[1, col].set(title=f"Lead over GA in {key} at equal design cost (> 0: ahead)", xlabel="design cost (propagations)",
                       ylabel="log-ratio")
        ax[1, col].legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training(runs: list[Run], path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for r in runs:
        h = r.state["history"]
        rounds = [x["round"] for x in h]
        ax[0].plot(rounds, [100 * x["mean_final_crosstalk"] for x in h], color=r.colour, alpha=0.5, label=f"{r.label}, training")
        val = [(x["round"], 100 * x["validation_crosstalk"]) for x in h if x.get("validation_crosstalk") is not None]
        if val:
            ax[0].plot(*zip(*val), "s-", color=r.colour, label=f"{r.label}, validation")
        score_val = [(x["round"], x["validation_score"]) for x in h if x.get("validation_score") is not None]
        if score_val:
            ax[1].plot(*zip(*score_val), "s-", color=r.colour, label=f"{r.label}, validation")
        train_score = [(x["round"], x["score"]) for x in h if x.get("score") is not None]
        if train_score:
            ax[1].plot(*zip(*train_score), color=r.colour, alpha=0.5, label=f"{r.label}, training")
        ax[2].plot(rounds, [sum(x[k] for k in ("kicks", "wfm_sweeps", "reverts")) for x in h], color=r.colour, label=r.label)
    ga = ga_validation_crosstalk(runs[0].state)
    if ga is not None:
        ax[0].axhline(100 * ga, color=COLOURS["GA"], ls="--", label="plain GA, validation")
    ax[1].axhline(0, color=COLOURS["GA"], ls="--", label="equal to GA")
    ax[0].set(title="Final crosstalk (%)", xlabel="round")
    ax[1].set(title="Score over GA (smallest margin; > 0 = better on all)", xlabel="round")
    ax[2].set(title="Interventions per training episode", xlabel="round")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_behaviour(runs: list[Run], seeds: list[int], path: Path) -> None:
    panels = [("step_scale", "step size (x authors')", True), ("beta", "beta (authors': 2)", False),
              ("gamma", "gamma (authors': 0)", False), ("focus", "focus strength (-1: authors' rule)", False)]
    fig, ax = plt.subplots(len(runs), 5, figsize=(20, 3.6 * len(runs)), squeeze=False)
    for row, r in zip(ax, runs):
        for a, (key, title, log) in zip(row, panels):
            for s in seeds:
                st = r.test[s]["rl"]["settings"]
                a.plot(st["budget_used"], st[key], color=r.colour, alpha=0.5)
            a.set(title=f"{r.label}: {title}", xlabel="design budget used", yscale="log" if log else "linear")
            a.grid(alpha=0.3)
        for k, p in enumerate(INTERVENTIONS):
            used = [b for s in seeds for b, q in zip(r.test[s]["rl"]["settings"]["budget_used"], r.test[s]["rl"]["settings"]["perturbation"]) if q == p]
            row[4].scatter(used, [k] * len(used), s=12, color=r.colour)
        row[4].set(title=f"{r.label}: interventions", xlabel="design budget used", xlim=(0, 1), yticks=range(len(INTERVENTIONS)),
                   yticklabels=INTERVENTIONS, ylim=(-0.5, len(INTERVENTIONS) - 0.5))
        row[4].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- problem pictures

def simulate(runs: list[Run], seed: int):
    """Propagate the problem's input modes through every method's saved masks (padded), on the CPU."""
    a = runs[0].args
    device, dtype = torch.device("cpu"), torch.complex64
    task = problem(load_speckle_sorter(DATA_PATH, a["n_modes"], a["n_px"], device, dtype), seed)
    mplc = MPLC(SystemConfig(n_px=a["n_px"], n_planes=a["planes"]), device, dtype)
    ga_final = runs[0].test[seed]["ga"]["final"]["crosstalk_per_mode"]
    gallery = sorted({0, int(ga_final.argmax()), task.n_modes - 1})   # first, GA's worst and last mode
    results = {}
    for label, colour, rec in designs(runs, seed):
        masks = rec["masks"].float()
        psi = propagate_padded(mplc, masks, task)
        results[label] = {"colour": colour, "masks": masks.numpy(), "metrics": sorter_metrics(psi, task),
                          "outputs": psi[gallery].numpy()}
        del psi
    return task, gallery, results


def plot_problem_overview(task, seed: int, path: Path) -> None:
    inputs = crop(task.inputs.numpy())
    n = len(inputs)
    cols = int(np.ceil(np.sqrt(n * 1.6)))
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(18, 0.75 * 18 * rows / cols + 1))
    left, right = fig.subfigures(1, 2, width_ratios=[1.6, 1])
    axes = left.subplots(rows, cols)
    for k, a in enumerate(axes.flat):
        a.axis("off")
        if k < n:
            a.imshow(complex_to_rgb(crop(inputs[k], 260)))
            a.set_title(str(k + 1), fontsize=6, pad=1)
    left.suptitle(f"Problem {seed}: the {n} input speckle modes (brightness = amplitude, colour = phase)", fontsize=10)

    a = right.subplots()
    channels = crop(task.channels.numpy())
    zoom = channel_region(channels.sum(axis=0))
    channels = channels[:, zoom[0], zoom[1]]
    spots = (np.abs(crop(task.targets.numpy())) ** 2).sum(axis=0)[zoom]
    a.imshow(spots, cmap="inferno")
    a.contour(channels.sum(axis=0), levels=[0.5], colors="white", linewidths=0.4)
    rows_idx, cols_idx = np.indices(spots.shape)
    for k, ch in enumerate(channels):
        a.text((ch * cols_idx).sum() / ch.sum(), (ch * rows_idx).sum() / ch.sum() - 9, str(k + 1), color="white",
               fontsize=6, ha="center")
    a.axis("off")
    right.suptitle("Output plane: target spot and channel of each mode", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_masks(results: dict, seed: int, path: Path) -> None:
    labels = list(results)
    rl = [l for l in labels if l not in ("WFM", "GA")]
    n_planes = results["GA"]["masks"].shape[0]
    rows = len(labels) + len(rl)
    fig, ax = plt.subplots(rows, n_planes, figsize=(2.8 * n_planes + 1, 2.7 * rows), squeeze=False, layout="constrained")
    for i, label in enumerate(labels):
        for p in range(n_planes):
            ax[i, p].imshow(np.mod(results[label]["masks"][p], 2 * np.pi), cmap="gray", vmin=0, vmax=2 * np.pi)
            ax[i, p].set_title(f"{label}, plane {p + 1}", fontsize=8)
    for i, label in enumerate(rl, start=len(labels)):
        for p in range(n_planes):
            diff = np.angle(np.exp(1j * (results[label]["masks"][p] - results["GA"]["masks"][p])))
            image = ax[i, p].imshow(diff, cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
            ax[i, p].set_title(f"{label} - GA, plane {p + 1}", fontsize=8)
        fig.colorbar(image, ax=list(ax[i]), fraction=0.02, label="phase difference (rad)")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"Phase masks on problem {seed} (grey: 0 to 2pi); bottom rows: where each run differs from GA", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def channel_region(channels: np.ndarray, margin: int = 40) -> tuple[slice, slice]:
    """The part of the output plane around the output channels, where the interesting light is."""
    rows, cols = np.nonzero(channels)
    return (slice(max(rows.min() - margin, 0), rows.max() + margin), slice(max(cols.min() - margin, 0), cols.max() + margin))


def plot_outputs(task, gallery: list[int], results: dict, seed: int, path: Path) -> None:
    labels = list(results)
    channels = crop(task.channels.numpy()).sum(axis=0)
    zoom = channel_region(channels)
    fig, ax = plt.subplots(len(gallery), 2 + len(labels), figsize=(2.9 * (2 + len(labels)), 3.4 * len(gallery)), squeeze=False)
    for row, mode in enumerate(gallery):
        ax[row, 0].imshow(complex_to_rgb(crop(task.inputs[mode].numpy(), 260)))
        ax[row, 0].set_title(f"mode {mode + 1}: input", fontsize=8)
        ax[row, 1].imshow((np.abs(crop(task.targets[mode].numpy())) ** 2)[zoom], cmap="inferno")
        ax[row, 1].contour(channels[zoom], levels=[0.5], colors="white", linewidths=0.4)
        ax[row, 1].set_title(f"mode {mode + 1}: target", fontsize=8)
        for col, label in enumerate(labels, start=2):
            intensity = (np.abs(crop(results[label]["outputs"][row])) ** 2)[zoom]
            db = 10 * np.log10(np.maximum(intensity / intensity.max(), 1e-5))
            ax[row, col].imshow(db, cmap="inferno", vmin=-40, vmax=0)
            ax[row, col].contour(channels[zoom], levels=[0.5], colors="white", linewidths=0.4)
            m = results[label]["metrics"]
            ax[row, col].set_title(f"{label}\ncrosstalk {100 * m.crosstalk_per_mode[mode]:.2f}%, "
                                   f"efficiency {100 * m.efficiency_per_mode[mode]:.1f}%", fontsize=7)
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"Problem {seed}: output intensity in dB (0 to -40, so light leaking into other channels is visible), "
                 "around the output channels (white circles)", fontsize=10)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_matrices(results: dict, seed: int, path: Path) -> None:
    labels = list(results)
    fig = plt.figure(figsize=(4.4 * len(labels), 9.5), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.25, 1])
    top = grid[0].subgridspec(1, len(labels))
    bottom = grid[1].subgridspec(1, 2)
    matrix_axes = []
    for i, label in enumerate(labels):
        power = results[label]["metrics"].power_matrix.numpy()
        db = 10 * np.log10(np.clip(power / power.sum(axis=0, keepdims=True), 1e-6, None))
        a = fig.add_subplot(top[i])
        n = len(power)
        image = a.imshow(db, cmap="viridis", vmin=-35, vmax=0, extent=(0.5, n + 0.5, n + 0.5, 0.5))
        a.set(title=f"{label} (dB)", xlabel="input mode", ylabel="output channel")
        matrix_axes.append(a)
    fig.colorbar(image, ax=matrix_axes, fraction=0.02, label="share of the mode's light in the channel (dB)")
    for k, (key, title) in enumerate([("crosstalk_per_mode", "Crosstalk per mode (%)"), ("efficiency_per_mode", "Efficiency per mode (%)")]):
        a = fig.add_subplot(bottom[k])
        for label in labels:
            values = 100 * getattr(results[label]["metrics"], key).numpy()
            a.plot(np.arange(1, len(values) + 1), values, "o-", ms=3, lw=0.8, color=results[label]["colour"], label=label)
        a.set(title=title, xlabel="mode", yscale="log" if key == "crosstalk_per_mode" else "linear")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    fig.suptitle(f"Problem {seed}: where each mode's light goes", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", help="train_rl_controller run folders")
    p.add_argument("--problem", type=int, default=0, help="test problem for the problem pictures (0 = the authors' original)")
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    args = p.parse_args()

    runs, taken = [], set()
    for i, folder in enumerate(args.runs):
        runs.append(load_run(folder, i, taken))
        taken.add(runs[-1].label)
    out = run_folder(args.out_root, "rl_comparison")
    seeds = common_problems(runs)

    plot_training(runs, out / "training_progress.png")
    recomputed = None
    if seeds:
        plot_answer(runs, seeds, out / "answer_margins.png")
        plot_final_metrics(runs, seeds, out / "final_metrics.png")
        plot_trends(runs, seeds, out / "trends_during_design.png")
        plot_behaviour(runs, seeds, out / "controller_behaviour.png")
        if args.problem in seeds:
            task, gallery, results = simulate(runs, args.problem)
            plot_problem_overview(task, args.problem, out / "problem_overview.png")
            plot_masks(results, args.problem, out / "masks_compared.png")
            plot_outputs(task, gallery, results, args.problem, out / "outputs_compared.png")
            plot_matrices(results, args.problem, out / "crosstalk_matrices.png")
            recomputed = {label: r["metrics"] for label, r in results.items()}
    write_log(out / "analysis.log", runs, seeds, args.problem, recomputed)


if __name__ == "__main__":
    main()
