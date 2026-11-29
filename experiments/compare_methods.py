"""Compare the design methods at one size, on the same test problems: WFM, vanilla GD, plain GA, tuned GA at
its dial settings, and GA steered by RL. With --sizes, gather such comparisons across sizes.

    python -m experiments.compare_methods outputs/<rl run> [outputs/<rl run 2> ...] [outputs/<tune_baselines run>]
    python -m experiments.compare_methods ... --problem 203        # problem pictures for test problem 203 (default 0)
    python -m experiments.compare_methods ... --robustness 11      # hardware-error test on 11 problems (CPU, minutes each)
    python -m experiments.compare_methods --sizes outputs/<comparison 1> outputs/<comparison 2> ...   # across sizes

Where the designs come from (each folder holds test_<method>_seed<k>.pt; all folders must be of one size):
  train_rl_controller.py runs   wfm, ga, rl (each run's controller is one method, named after its reward;
                                "no retraining" when it is a network trained at another size: --init-policy --rounds 0)
  tune_baselines.py runs        tuned-ga-b<beta> (one per dial setting), gd
Plain GA and WFM are taken from the first folder that has them. Only test problems that every method has
are compared (paired design).

The verdict (the sorter plan in CLAUDE.md). Every finished design is a dot (efficiency, crosstalk). On each
test problem, the opponents' line joins the dots of WFM, vanilla GD, plain GA and tuned GA at every dial setting
that no other of these dots beats on both numbers, by straight lines in (efficiency, ln crosstalk); below the
leftmost kept dot it is flat (that dot has more light and less crosstalk). An RL design's margin is
ln(line's crosstalk at its efficiency / its crosstalk): > 0 = below the line = better. It is undefined when the
design has more light than every opponent (then GA needs another dial setting: tune_baselines --betas).
Yes at this size: Wilcoxon signed-rank p < 0.01 after Holm over the RL runs compared here, and a positive median.
Beside it, the strict check: margins over plain GA on crosstalk, efficiency, worst-mode crosstalk and speed
(rl/ga_comparison.py; score >= 0 = at least as good on all four).

Writes outputs/method_comparison_<date_time>/ (or --out):
  analysis.log               every number: sources, summary per method, every design, the verdict, the measuring-cost
                             check, the strict check against plain GA, behaviour, robustness
  comparison.pt              the size and each RL run's margins over the line, for --sizes
  crosstalk_vs_light.png     THE answer: every test problem's dots, the opponents' line and RL; the margins
  answer_margins.png         the strict check: each RL run's margins over plain GA on every metric, per problem
  final_metrics.png          final crosstalk, efficiency, worst mode, and the cost to reach plain GA's final crosstalk
  trends_during_design.png   crosstalk and efficiency against design cost (median and IQR), and the lead over plain GA
  training_progress.png      the RL runs' learning curves side by side
  controller_behaviour.png   the knob settings during a design: RL runs and tuned GA
  robustness.png             (--robustness) how much worse each method gets with 8-bit phase and +-1 px misalignment
  problem_overview.png       the problem: all input speckle modes and the output spots
  masks_compared.png         the masks, and where the GA-based ones differ from plain GA's
  outputs_compared.png       input, target and each method's output (dB, so leaked light is visible), three modes
  crosstalk_matrices.png     power of each mode in each channel (dB) per method; per-mode crosstalk and efficiency
The trends, behaviour and problem pictures show tuned GA at one dial setting (beta 2, the authors', or the closest).
With --sizes: analysis.log and gain_vs_size.png (Holm over every size and RL run in it).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mplc.optics import MPLC, SystemConfig
from mplc.run_log import complex_to_rgb, key_values, now, pct, run_folder, table
from mplc.sorter import BASES_SIZE, DATA_PATH, evaluate_padded, load_speckle_sorter, problem, propagate_padded, sorter_metrics
from rl.env import PERTURBATIONS
from rl.ga_comparison import METRICS, complete_trace, holm, margin_statistics, margins_against, score, verdict

BASELINES = {   # key in the file names -> label, colour; in the order they are shown
    "wfm": ("WFM", "tab:green"),
    "gd": ("Vanilla GD", "tab:purple"),
    "ga": ("GA", "tab:red"),
}
TUNED = "tuned-ga"                 # file keys tuned-ga-b<beta>, one per dial setting
AUTHORS_BETA = 2.0
RL_LABELS = {"beat_ga": "RL+GA (beat GA)", "crosstalk": "RL+GA (crosstalk)"}
RL_COLOURS = ["tab:blue", "tab:cyan", "tab:brown", "tab:olive"]
INTERVENTIONS = PERTURBATIONS[1:]
FINALS = [("crosstalk", "final crosstalk (%)", True), ("efficiency", "efficiency (%)", False),
          ("worst_crosstalk", "worst-mode crosstalk (%)", True), ("loc_fidelity", "fidelity (%)", False)]
SIGNIFICANCE = 0.01                # the plan's p < 0.01; between 0.001 and this: borderline, 30 test problems
BORDERLINE = 0.001
PAD = 200                          # evaluate_padded's padding per side (for the measuring cost)
CONDITIONS = ["ideal", "8-bit", "misaligned"]


@dataclass
class Method:
    key: str                      # "wfm", "gd", "ga", "tuned-ga" or "rl"
    label: str
    colour: object
    folder: Path
    designs: dict[int, dict]      # test problem seed -> record
    setup: dict                   # the run's settings (n_modes, planes, n_px, ...)
    run: dict = field(default_factory=dict)   # RL only: "state", "args", "best_round"
    beta: float | None = None     # tuned GA only: its dial setting

    @property
    def padded_trace(self) -> bool:
        """Its trace holds padded metrics at the same design costs as GA's (all but WFM)."""
        return self.key != "wfm"

    @property
    def steers_ga(self) -> bool:
        return self.key in (TUNED, "rl")


def folder_setup(folder: Path) -> tuple[dict, dict | None]:
    """A run folder's settings, and a training run's state (None for tune_baselines runs)."""
    if (folder / "checkpoint.pt").exists():
        state = torch.load(folder / "checkpoint.pt", weights_only=True)["state"]
        return {"reward": "crosstalk", **state["args"]}, state   # runs before --reward existed trained on crosstalk
    return torch.load(folder / "state.pt", weights_only=True)["args"], None


def load_methods(folders: list[Path]) -> list[Method]:
    baselines: dict[str, Method] = {}
    tuned: dict[float, Method] = {}
    controllers: list[Method] = []
    sizes = set()
    for folder in folders:
        setup, state = folder_setup(folder)
        sizes.add((setup["n_modes"], setup["planes"], setup["n_px"]))
        designs: dict[str, dict[int, dict]] = {}
        for path in folder.glob("test_*_seed*.pt"):
            _, key, seed = path.stem.split("_")
            designs.setdefault(key, {})[int(seed.removeprefix("seed"))] = torch.load(path, weights_only=True)
        for key, (label, colour) in BASELINES.items():
            if key in designs and key not in baselines:
                baselines[key] = Method(key, label, colour, folder, designs[key], setup)
        for key in designs:
            if key.startswith(TUNED):
                beta = float(key.removeprefix(f"{TUNED}-b")) if key != TUNED else AUTHORS_BETA   # runs before the dial settings
                tuned.setdefault(beta, Method(TUNED, f"Tuned GA, beta {beta:g}", "", folder, designs[key], setup, beta=beta))
        if "rl" in designs:
            label = RL_LABELS[setup["reward"]]
            if setup.get("init_policy") and setup.get("rounds") == 0:
                label += " (no retraining)"
            if any(m.label == label for m in controllers):
                label += f" [{folder.name.rsplit('_', 1)[-1]}]"
            best = folder / "policy_best.pt"
            controllers.append(Method("rl", label, RL_COLOURS[len(controllers) % len(RL_COLOURS)], folder, designs["rl"], setup,
                                      {"state": state, "args": setup,
                                       "best_round": torch.load(best, weights_only=True)["round"] if best.exists() else None}))
    if len(sizes) > 1:
        raise SystemExit(f"the folders hold different sizes (modes, masks, pixels) {sorted(sizes)}: compare one size at a time")
    if "ga" not in baselines:
        raise SystemExit("no plain-GA test designs in the given folders (a train_rl_controller run has them)")
    dial = [tuned[b] for b in sorted(tuned)]
    for m, c in zip(dial, plt.cm.Oranges(np.linspace(0.45, 0.95, len(dial)))):
        m.colour = tuple(float(x) for x in c)
    return [baselines[k] for k in BASELINES if k in baselines] + dial + controllers


def common_problems(methods: list[Method]) -> list[int]:
    return sorted(set.intersection(*(set(m.designs) for m in methods)))


def method(methods: list[Method], key: str) -> Method | None:
    return next((m for m in methods if m.key == key), None)


def rl_runs(methods: list[Method]) -> list[Method]:
    return [m for m in methods if m.key == "rl"]


def opponents(methods: list[Method]) -> list[Method]:
    return [m for m in methods if m.key != "rl"]


def shown(methods: list[Method]) -> list[Method]:
    """The methods in the trend, behaviour and problem pictures: tuned GA only at the dial setting nearest the authors'."""
    dial = [m for m in methods if m.key == TUNED]
    nearest = min(dial, key=lambda m: abs(m.beta - AUTHORS_BETA)) if dial else None
    return [m for m in methods if m.key != TUNED or m is nearest]


def size_of(methods: list[Method]) -> tuple[int, int]:
    return methods[0].setup["n_modes"], methods[0].setup["planes"]


def cost_to_reach(record: dict, crosstalk: float) -> float:
    """Design cost at the first pause with crosstalk <= `crosstalk`; nan if never reached."""
    t = record["trace"]
    return next((float(p) for p, c in zip(t["propagations"], t["crosstalk"]) if c <= crosstalk), float("nan"))


def on_grid(trace: dict, key: str, grid: np.ndarray) -> np.ndarray:
    """A trace's values at the design costs `grid` (interpolated in log)."""
    return np.exp(np.interp(grid, trace["propagations"], np.log(trace[key])))


def crop(x: np.ndarray, size: int = BASES_SIZE) -> np.ndarray:
    start = (x.shape[-1] - size) // 2
    return x[..., start:start + size, start:start + size]


def median_iqr(values: list[float], scale: float = 100, digits: int = 3) -> str:
    v = np.array(values, dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return "n/a"
    q1, q2, q3 = np.percentile(scale * v, [25, 50, 75])
    return f"{q2:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"


def less_crosstalk(margin) -> np.ndarray:
    """A margin as '% less crosstalk' (margin 0.1 = 9.5% less)."""
    return 100 * (1 - np.exp(-np.asarray(margin, dtype=float)))


# ---------------------------------------------------------------- the verdict: the opponents' line

def front(dots: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The dots (efficiency, crosstalk) that no other dot beats on both numbers, by increasing efficiency
    (so with increasing crosstalk)."""
    kept, lowest = [], math.inf
    for e, c in sorted(dots, key=lambda d: (-d[0], d[1])):
        if c < lowest:
            kept.append((e, c))
            lowest = c
    return kept[::-1]


def line_crosstalk(dots: list[tuple[float, float]], efficiency: float) -> float:
    """The opponents' crosstalk at this efficiency; nan beyond the dot with the most light."""
    f = front(dots)
    if efficiency <= f[0][0]:
        return f[0][1]
    if efficiency > f[-1][0]:
        return math.nan
    return float(np.exp(np.interp(efficiency, [e for e, _ in f], [math.log(c) for _, c in f])))


def final_points(methods: list[Method], seeds: list[int]) -> dict[str, list[tuple[float, float]]]:
    """(efficiency, crosstalk) of every method's final design on each problem."""
    return {m.label: [(m.designs[s]["final"]["efficiency"], m.designs[s]["final"]["crosstalk"]) for s in seeds] for m in methods}


def line_margins(points: dict[str, list[tuple[float, float]]], methods: list[Method]) -> dict[str, list[float]]:
    """Each RL run's margin over the opponents' line on every problem: ln(line / RL crosstalk), nan = more light
    than every opponent."""
    out = {}
    for m in rl_runs(methods):
        values = []
        for i, (e, c) in enumerate(points[m.label]):
            line = line_crosstalk([points[o.label][i] for o in opponents(methods)], e)
            values.append(math.log(line / c) if not math.isnan(line) else math.nan)
        out[m.label] = values
    return out


def line_statistics(margins: dict[str, list[float]]) -> dict[str, dict]:
    """Per RL run: problems, how many below the line and outside it, median and IQR margin, Wilcoxon p,
    Holm p over the runs, and the verdict."""
    from scipy.stats import wilcoxon

    stats = {}
    for label, values in margins.items():
        v = np.array([x for x in values if not math.isnan(x)])
        p = float(wilcoxon(v).pvalue) if len(v) > 1 and np.any(v != 0) else math.nan
        q1, q2, q3 = np.percentile(v, [25, 50, 75]) if len(v) else (math.nan,) * 3
        stats[label] = {"n": len(v), "outside": len(values) - len(v), "below": int((v > 0).sum()),
                        "median": float(q2), "q1": float(q1), "q3": float(q3), "p": p}
    for s, adjusted in zip(stats.values(), holm([s["p"] for s in stats.values()])):
        s["holm_p"] = adjusted
        s["yes"] = bool(adjusted < SIGNIFICANCE and s["median"] > 0)
        s["borderline"] = bool(BORDERLINE < s["p"] < SIGNIFICANCE)
    return stats


def measuring_cost(m: Method, ga: Method, seeds: list[int]) -> tuple[float, float]:
    """RL's padded measurements during a design as a fraction of the budget (upper estimate: each counted as
    planes + 1 propagations on the padded grid), and how much plain GA lowers its crosstalk over that last
    fraction of its budget (median log-ratio over the problems)."""
    n_px, planes = m.setup["n_px"], m.setup["planes"]
    per_measurement = (planes + 1) * ((n_px + 2 * PAD) / n_px) ** 2
    fractions, gains = [], []
    for s in seeds:
        budget = ga.designs[s]["propagations"]
        x = len(m.designs[s]["trace"]["propagations"]) * per_measurement / budget
        t = complete_trace(ga.designs[s])
        fractions.append(x)
        gains.append(math.log(float(on_grid(t, "crosstalk", np.array([budget * (1 - x)]))[0]) / t["crosstalk"][-1]))
    return float(np.median(fractions)), float(np.median(gains))


# ---------------------------------------------------------------- log

def answer_lines(methods: list[Method], reference: Method, seeds: list[int]) -> list[str]:
    """Every RL run against `reference` on every metric: margin statistics with Holm correction, and the verdict."""
    stats = {m.label: margin_statistics([margins_against(m.designs[s], reference.designs[s]) for s in seeds])
             for m in rl_runs(methods)}
    adjusted = iter(holm([s["p"] for rows in stats.values() for s in rows]))
    lines = []
    for m in rl_runs(methods):
        rows = [[s["metric"], f"{s['median']:+.4f}", f"{s['min']:+.4f}", f"{s['max']:+.4f}", f"{s['at_least']}/{s['n']}",
                 f"{s['p']:.3g}", f"{next(adjusted):.3g}"] for s in stats[m.label]]
        lines += [f"{m.label} against {reference.label}"]
        lines += table([f"margin over {reference.key}", "median", "min", "max", f"problems_>=_{reference.key}",
                        "wilcoxon_p", "holm_p"], rows)
        lines += verdict([margins_against(m.designs[s], reference.designs[s]) for s in seeds], reference.label) + [""]
    return lines


def verdict_lines(methods: list[Method], seeds: list[int], margins: dict, stats: dict, tune_folder: str) -> list[str]:
    points = final_points(methods, seeds)
    ga = method(methods, "ga")
    lines = [f"opponents: {', '.join(m.label for m in opponents(methods))}"]
    for m in rl_runs(methods):
        rows = []
        for i, s in enumerate(seeds):
            e, c = points[m.label][i]
            line = line_crosstalk([points[o.label][i] for o in opponents(methods)], e)
            mg = margins[m.label][i]
            rows.append([str(s), pct(c), pct(e), "beyond" if math.isnan(line) else pct(line),
                         "" if math.isnan(mg) else f"{mg:+.4f}", "" if math.isnan(mg) else f"{less_crosstalk(mg):+.1f}"])
        lines += [f"{m.label}, problem by problem"]
        lines += table(["seed", "crosstalk_pct", "efficiency_pct", "line_crosstalk_pct", "margin", "less_crosstalk_pct"], rows) + [""]
    rows = [[label, f"{s['below']}/{s['n']}", str(s["outside"]), f"{s['median']:+.4f}",
             f"{less_crosstalk(s['median']):+.1f} [{less_crosstalk(s['q1']):+.1f}, {less_crosstalk(s['q3']):+.1f}]",
             f"{s['p']:.3g}", f"{s['holm_p']:.3g}", "YES" if s["yes"] else "no"] for label, s in stats.items()]
    lines += table(["method", "below_line", "outside", "median_margin", "less_crosstalk_pct median [IQR]",
                    "wilcoxon_p", "holm_p", "better"], rows)
    for m in rl_runs(methods):
        s = stats[m.label]
        if s["borderline"]:
            lines += [f"{m.label}: borderline (p between {BORDERLINE} and {SIGNIFICANCE}): repeat at this size with 30 test problems"]
        if s["outside"]:
            lines += [f"{m.label}: on {s['outside']} problem(s) more light than every opponent: add a smaller dial setting, "
                      f"python -m experiments.tune_baselines --resume outputs/{tune_folder} --betas <smaller beta>"]
        fraction, gain = measuring_cost(m, ga, seeds)
        ok = s["median"] > gain
        lines += [f"{m.label}: measuring cost {100 * fraction:.2f}% of the budget; plain GA gains {gain:.4f} (log-ratio) in its last "
                  f"{100 * fraction:.2f}%; median margin {s['median']:+.4f} "
                  + ("> that: the measuring cost cannot change the verdict" if ok
                     else "<= that: rerun the opponents with that extra budget before concluding")]
    return lines + [""]


def write_log(path: Path, methods: list[Method], seeds: list[int], problem_seed: int, margins: dict, stats: dict,
              recomputed: dict | None, robustness: dict | None) -> None:
    ga = method(methods, "ga")
    n_modes, planes = size_of(methods)
    tune_folder = next((m.folder.name for m in methods if m.key == TUNED), "<tune_baselines run>")
    lines = ["METHOD COMPARISON", ""] + key_values({"written": now(), "modes": n_modes, "masks": planes,
                                                     "test_problems": " ".join(map(str, seeds)), "problems": len(seeds)}) + [""]
    lines += ["[definitions]",
              "all crosstalk/efficiency/fidelity numbers padded (no FFT wrap-around), in %, mode averages unless 'worst'",
              "the opponents' line (per problem): the dots (efficiency, crosstalk) of every method but RL that no other of "
              "them beats on both numbers, joined in (efficiency, ln crosstalk); flat below the leftmost one",
              "margin over the line: ln(line's crosstalk at RL's efficiency / RL's crosstalk), > 0 = below the line = better; "
              "less_crosstalk_pct = 100 (1 - exp(-margin)); 'beyond' = more light than every opponent (no margin)",
              f"better at this size: Wilcoxon signed-rank (two-sided) p < {SIGNIFICANCE} after Holm over the RL runs here, median > 0",
              "strict check, margin over plain GA: log-ratio, > 0 = better; speed = average over all pauses of ln(C_GA / C) at "
              "equal design cost; score = the smallest margin (>= 0: at least as good on all four)",
              "median [IQR]: over the test problems; cost_to_ga_final: design cost (propagations) at which the design first "
              "reached plain GA's final crosstalk on the same problem ('never' counts the problems where it did not)", ""]

    rows = []
    for m in methods:
        extra = f"dial beta {m.beta:g}, config {m.designs[seeds[0]]['config_key']}" if m.key == TUNED and seeds else ""
        if m.key == "rl":
            extra = f"reward {m.run['args']['reward']}, {m.run['state']['round']} rounds, best policy from round {m.run['best_round']}"
            if m.run["args"].get("init_policy"):
                extra += f", started from {m.run['args']['init_policy']}"
        rows.append([m.label, m.folder.name, extra])
    lines += ["[methods]"] + table(["method", "from folder", "notes"], rows) + [""]

    rows = []
    for m in methods:
        d = [m.designs[s] for s in seeds]
        costs = [cost_to_reach(r, ga.designs[s]["final"]["crosstalk"]) if m.padded_trace else float("nan")
                 for r, s in zip(d, seeds)]
        never = sum(np.isnan(c) for c in costs) if m.padded_trace else None
        rows.append([m.label] + [median_iqr([r["final"][k] for r in d]) for k, _, _ in FINALS]
                    + [median_iqr([r["propagations"] for r in d], scale=1, digits=0),
                       median_iqr(costs, scale=1, digits=0) + ("" if never is None else f" (never: {never})")])
    lines += ["[summary]  median [IQR] over the test problems"]
    lines += table(["method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "fidelity_pct", "propagations",
                    "cost_to_ga_final"], rows) + [""]

    rows = []
    for s in seeds:
        for m in methods:
            r, f = m.designs[s], m.designs[s]["final"]
            mg = margins_against(r, ga.designs[s]) if m.padded_trace and m is not ga else None
            rows.append([str(s), m.label, pct(f["crosstalk"]), pct(f["efficiency"]), pct(f["worst_crosstalk"]),
                         pct(f["loc_fidelity"]), str(r["propagations"])]
                        + ["" if mg is None else f"{mg[k]:+.4f}" for k in METRICS] + ["" if mg is None else f"{score(mg):+.4f}"])
    lines += ["[problems]  every design; margins over plain GA on the same problem"]
    lines += table(["seed", "method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "fidelity_pct",
                    "propagations", *[f"margin_{k}" for k in METRICS], "score"], rows) + [""]

    if rl_runs(methods):
        lines += ["[verdict: the opponents' line]"] + verdict_lines(methods, seeds, margins, stats, tune_folder)
        lines += ["[strict check: against plain GA on every metric]"] + answer_lines(methods, ga, seeds)

    for m in [m for m in shown(methods) if m.steers_ga]:
        d = [m.designs[s] for s in seeds]
        decisions = [x for r in d for x in zip(r["settings"]["beta"], r["settings"]["gamma"], r["settings"]["focus"])]
        behaviour = {f"{p} per design": f"{np.mean([r['interventions'].get(p, 0) for r in d]):.2f}" for p in INTERVENTIONS}
        behaviour.update({
            "final step size (x authors')": f"{np.mean([r['settings']['step_scale'][-1] for r in d]):.3f}",
            "mean beta (authors' 2)": f"{np.mean([b for b, _, _ in decisions]):.3f}",
            "mean gamma (authors' 0)": f"{np.mean([g for _, g, _ in decisions]):+.3f}",
            "share of decisions with focus": f"{np.mean([f >= 0 for _, _, f in decisions]):.3f}",
        })
        lines += [f"[behaviour]  {m.label}, its test designs"] + key_values(behaviour) + [""]

    if robustness:
        rows = []
        for label, by_cond in robustness["results"].items():
            ideal = by_cond["ideal"]
            for cond, v in by_cond.items():
                rows.append([label, cond, median_iqr(v["crosstalk"]), median_iqr(v["efficiency"]),
                             f"{np.median(np.array(v['crosstalk']) / ideal['crosstalk']):.3f}",
                             f"{np.median(np.array(v['efficiency']) / ideal['efficiency']):.3f}"])
        lines += [f"[robustness]  problems {' '.join(map(str, robustness['seeds']))}; 8-bit = phase rounded to 256 levels; "
                  f"misaligned = every mask shifted by -1, 0 or +1 px in x and y at random (mean of {robustness['draws']} draws, "
                  "the same shifts for every method); ratios: imperfect / ideal, median"]
        lines += table(["method", "condition", "crosstalk_pct", "efficiency_pct", "crosstalk_ratio", "efficiency_ratio"], rows) + [""]
        rows = []
        for cond, by_run in robustness["line"].items():
            for label, s in line_statistics(by_run).items():
                rows.append([cond, label, f"{s['below']}/{s['n']}", f"{less_crosstalk(s['median']):+.1f}", f"{s['p']:.3g}"])
        lines += ["[robustness: the verdict redone]  the opponents' line from the opponents' imperfect designs"]
        lines += table(["condition", "method", "below_line", "less_crosstalk_pct_median", "wilcoxon_p"], rows) + [""]

    if recomputed:
        rows = [[label, pct(mt.crosstalk), pct(mt.efficiency), pct(mt.crosstalk_per_mode.max().item()), pct(mt.loc_fidelity)]
                for label, mt in recomputed.items()]
        lines += [f"[problem {problem_seed}]  recomputed from the saved masks (padded); should match [problems]"]
        lines += table(["method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "fidelity_pct"], rows) + [""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- figures of the results

def plot_line(methods: list[Method], seeds: list[int], margins: dict, stats: dict, path: Path) -> None:
    """The answer: on every test problem, the opponents' dots, their line and RL's design; first panel: the margins."""
    runs, opp = rl_runs(methods), opponents(methods)
    points = final_points(methods, seeds)
    cols = 4
    rows = math.ceil((len(seeds) + 1) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.1 * rows), squeeze=False)
    a = axes[0, 0]
    for j, m in enumerate(runs):
        v = less_crosstalk(margins[m.label])
        a.scatter(j + np.linspace(-0.15, 0.15, len(v)), v, color=m.colour, s=16, zorder=3)
        s = stats[m.label]
        a.hlines(less_crosstalk(s["median"]), j - 0.3, j + 0.3, color=m.colour, lw=2.5, zorder=4)
    a.axhline(0, color="grey", lw=1)
    a.set(xticks=range(len(runs)), xlim=(-0.6, len(runs) - 0.4),
          title="Less crosstalk than the opponents' line (%)\nat the same light (dots: problems; bar: median)")
    a.set_xticklabels([f"{m.label}\nbetter: {'YES' if stats[m.label]['yes'] else 'no'}" for m in runs], fontsize=7)
    a.grid(alpha=0.3, axis="y")
    for i, s in enumerate(seeds):
        a = axes.flat[i + 1]
        dots = [points[o.label][i] for o in opp]
        for o, (e, c) in zip(opp, dots):
            a.scatter(100 * e, 100 * c, color=o.colour, s=28, zorder=3, label=o.label)
        f = front(dots)
        leftmost = min([e for e, _ in dots] + [points[m.label][i][0] for m in runs])
        line = [(leftmost, f[0][1])] + f if leftmost < f[0][0] else f
        a.plot([100 * e for e, _ in line], [100 * c for _, c in line], color="grey", lw=1.5, zorder=2, label="opponents' line")
        for m in runs:
            e, c = points[m.label][i]
            a.scatter(100 * e, 100 * c, marker="*", s=160, color=m.colour, edgecolor="black", lw=0.6, zorder=4, label=m.label)
        a.set(yscale="log", title=f"test problem {s}", xlabel="efficiency (%)", ylabel="crosstalk (%)")
        a.grid(alpha=0.3, which="both")
    if seeds:
        axes.flat[1].legend(fontsize=6)
    for a in axes.flat[len(seeds) + 1:]:
        a.axis("off")
    n_modes, planes = size_of(methods)
    fig.suptitle(f"{n_modes} modes, {planes} masks: is RL below the opponents' line (less crosstalk at the same light)?", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_answer(methods: list[Method], reference: Method, seeds: list[int], path: Path) -> None:
    judged = rl_runs(methods)
    if not judged:
        return
    x = np.arange(len(seeds))
    fig, axes = plt.subplots(len(judged), 1, figsize=(12, 3.6 * len(judged)), squeeze=False)
    for ax, m in zip(axes[:, 0], judged):
        per_problem = [margins_against(m.designs[s], reference.designs[s]) for s in seeds]
        for j, k in enumerate(METRICS):
            ax.plot(x + (j - 1.5) * 0.15, [p[k] for p in per_problem], "o", label=k)
        ax.plot(x, [score(p) for p in per_problem], "k_", ms=22, mew=2, label="score (smallest)")
        ax.axhline(0, color="grey", lw=1)
        at_least = sum(score(p) >= 0 for p in per_problem)
        ax.set_title(f"Strict check, {m.label} against {reference.label}: at least as good on all four metrics in "
                     f"{at_least}/{len(seeds)} problems", fontsize=10, color=m.colour)
        ax.set(xticks=x, xticklabels=[str(s) for s in seeds], ylabel=f"margin over {reference.label}")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, ncol=5)
    axes[-1, 0].set_xlabel(f"test problem (seed)    > 0: better than {reference.label};  all >= 0: at least as good on every metric")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_final_metrics(methods: list[Method], seeds: list[int], path: Path) -> None:
    """One dot per test problem, a bar at the median; lines join the same problem across methods."""
    ga = method(methods, "ga")
    panels = [(k, t, log) for k, t, log in FINALS if k != "loc_fidelity"] + [("cost", "cost to reach plain GA's final crosstalk\n(x plain GA's budget; top = never)", False)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.8))
    x = np.arange(len(methods))
    for ax, (key, title, log) in zip(axes, panels):
        values = []
        for m in methods:
            if key == "cost":
                v = [cost_to_reach(m.designs[s], ga.designs[s]["final"]["crosstalk"]) / ga.designs[s]["propagations"]
                     if m.padded_trace else np.nan for s in seeds]
                v = [1.1 if np.isnan(c) and m.padded_trace else c for c in v]
            else:
                v = [100 * m.designs[s]["final"][key] for s in seeds]
            values.append(np.array(v, dtype=float))
        for s_index in range(len(seeds)):
            ax.plot(x, [v[s_index] for v in values], color="grey", alpha=0.15, lw=0.8)
        for i, (m, v) in enumerate(zip(methods, values)):
            jitter = np.linspace(-0.12, 0.12, len(v))
            ax.scatter(i + jitter, v, color=m.colour, s=14, zorder=3)
            if not np.all(np.isnan(v)):
                ax.hlines(np.nanmedian(v), i - 0.3, i + 0.3, color=m.colour, lw=2.5, zorder=4)
        ax.set(title=title, xticks=x, yscale="log" if log else "linear")
        ax.set_xticklabels([m.label for m in methods], rotation=30, ha="right", fontsize=8)
        ax.grid(alpha=0.3, which="both", axis="y")
    fig.suptitle(f"Final results on {len(seeds)} test problems (dots: problems; bars: medians)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trends(methods: list[Method], seeds: list[int], path: Path) -> None:
    ga = method(methods, "ga")
    ga_traces = [complete_trace(ga.designs[s]) for s in seeds]
    grid = np.array(ga_traces[0]["propagations"][1:], dtype=float)   # GA's pauses (the same on every problem)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    curves = [(m, [complete_trace(m.designs[s]) for s in seeds]) for m in methods if m.padded_trace]
    for col, (key, unit) in enumerate([("crosstalk", "crosstalk (%)"), ("efficiency", "efficiency (%)")]):
        for m, traces in curves:
            values = 100 * np.array([on_grid(t, key, grid) for t in traces])
            ax[0, col].plot(grid, np.median(values, axis=0), color=m.colour, label=m.label)
            ax[0, col].fill_between(grid, *np.percentile(values, [25, 75], axis=0), color=m.colour, alpha=0.2)
        wfm = method(methods, "wfm")
        if wfm:   # WFM: only its final design, at its own cost
            ax[0, col].plot(np.median([wfm.designs[s]["propagations"] for s in seeds]),
                            np.median([100 * wfm.designs[s]["final"][key] for s in seeds]), "*", ms=14, color=wfm.colour,
                            label=f"{wfm.label} (final, its own cost)")
        ax[0, col].set(title=f"Padded {unit} during design (median, 25-75% over problems)", xlabel="design cost (propagations)",
                       ylabel=unit, yscale="log" if key == "crosstalk" else "linear")
        ax[0, col].legend(fontsize=8)
        for m, traces in curves:
            if m is ga:
                continue
            ga_values = np.array([on_grid(t, key, grid) for t in ga_traces])
            values = np.array([on_grid(t, key, grid) for t in traces])
            lead = np.log(ga_values / values) if key == "crosstalk" else np.log(values / ga_values)
            for row in lead:
                ax[1, col].plot(grid, row, color=m.colour, alpha=0.12, lw=0.8)
            ax[1, col].plot(grid, np.median(lead, axis=0), color=m.colour, lw=2, label=f"{m.label} (median)")
        ax[1, col].axhline(0, color=ga.colour, ls="--", lw=1, label="plain GA")
        ax[1, col].set(title=f"Lead over plain GA in {key} at equal design cost (> 0: ahead)", xlabel="design cost (propagations)",
                       ylabel="log-ratio")
        ax[1, col].legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training(methods: list[Method], path: Path) -> None:
    runs = [m for m in rl_runs(methods) if m.run["state"]["history"]]
    if not runs:
        return
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for m in runs:
        h = m.run["state"]["history"]
        rounds = [x["round"] for x in h]
        ax[0].plot(rounds, [100 * x["mean_final_crosstalk"] for x in h], color=m.colour, alpha=0.5, label=f"{m.label}, training")
        val = [(x["round"], 100 * x["validation_crosstalk"]) for x in h if x.get("validation_crosstalk") is not None]
        if val:
            ax[0].plot(*zip(*val), "s-", color=m.colour, label=f"{m.label}, validation")
        score_val = [(x["round"], x["validation_score"]) for x in h if x.get("validation_score") is not None]
        if score_val:
            ax[1].plot(*zip(*score_val), "s-", color=m.colour, label=f"{m.label}, validation")
        train_score = [(x["round"], x["score"]) for x in h if x.get("score") is not None]
        if train_score:
            ax[1].plot(*zip(*train_score), color=m.colour, alpha=0.5, label=f"{m.label}, training")
        ax[2].plot(rounds, [sum(x[k] for k in ("kicks", "wfm_sweeps", "reverts")) for x in h], color=m.colour, label=m.label)
    state = runs[0].run["state"]
    if state.get("validation_ga"):
        ga = float(np.mean([t["crosstalk"][-1] for t in state["validation_ga"].values()]))
    else:   # runs before 2026-11-26
        ga = float(np.mean(state["validation_baseline"]))
    ax[0].axhline(100 * ga, color=BASELINES["ga"][1], ls="--", label="plain GA, validation")
    ax[1].axhline(0, color=BASELINES["ga"][1], ls="--", label="equal to plain GA")
    ax[0].set(title="Final crosstalk (%)", xlabel="round")
    ax[1].set(title="Score over plain GA (smallest margin; > 0 = better on all)", xlabel="round")
    ax[2].set(title="Interventions per training episode", xlabel="round")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_behaviour(methods: list[Method], seeds: list[int], path: Path) -> None:
    steering = [m for m in methods if m.steers_ga]
    if not steering:
        return
    panels = [("step_scale", "step size (x authors')", True), ("beta", "beta (authors': 2)", False),
              ("gamma", "gamma (authors': 0)", False), ("focus", "focus strength (-1: authors' rule)", False)]
    fig, ax = plt.subplots(len(steering), 5, figsize=(20, 3.6 * len(steering)), squeeze=False)
    for row, m in zip(ax, steering):
        for a, (key, title, log) in zip(row, panels):
            for s in seeds:
                st = m.designs[s]["settings"]
                a.plot(st["budget_used"], st[key], color=m.colour, alpha=0.5)
            a.set(title=f"{m.label}: {title}", xlabel="design budget used", yscale="log" if log else "linear")
            a.grid(alpha=0.3)
        for k, p in enumerate(INTERVENTIONS):
            used = [b for s in seeds for b, q in zip(m.designs[s]["settings"]["budget_used"], m.designs[s]["settings"]["perturbation"]) if q == p]
            row[4].scatter(used, [k] * len(used), s=12, color=m.colour)
        row[4].set(title=f"{m.label}: interventions", xlabel="design budget used", xlim=(0, 1), yticks=range(len(INTERVENTIONS)),
                   yticklabels=INTERVENTIONS, ylim=(-0.5, len(INTERVENTIONS) - 0.5))
        row[4].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- recomputed from the saved masks (CPU)

def simulator(methods: list[Method]) -> tuple[MPLC, object]:
    """A CPU simulator and the base problem data, at the size of the compared designs."""
    setup = methods[0].setup
    device, dtype = torch.device("cpu"), torch.complex64
    base = load_speckle_sorter(DATA_PATH, setup["n_modes"], setup["n_px"], device, dtype)
    return MPLC(SystemConfig(n_px=setup["n_px"], n_planes=setup["planes"]), device, dtype), base


def quantised(masks: torch.Tensor, levels: int = 256) -> torch.Tensor:
    """The phase rounded to `levels` steps over 2 pi (an 8-bit modulator)."""
    q = 2 * math.pi / levels
    return torch.round(torch.remainder(masks, 2 * math.pi) / q) * q


def misaligned(masks: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Every mask shifted by -1, 0 or +1 pixel in x and in y, at random."""
    shifts = torch.randint(-1, 2, (len(masks), 2), generator=generator)
    return torch.stack([torch.roll(mask, (int(dy), int(dx)), dims=(0, 1)) for mask, (dy, dx) in zip(masks, shifts)])


def robustness_test(methods: list[Method], seeds: list[int], draws: int = 3) -> dict:
    """Every method's designs with 8-bit phase and with misaligned masks (the same shifts for every method on a
    problem), and the verdict redone with those imperfect designs."""
    mplc, base = simulator(methods)
    results = {m.label: {c: {"crosstalk": [], "efficiency": []} for c in CONDITIONS} for m in methods}
    for s in seeds:
        task = problem(base, s)
        for m in methods:
            masks = m.designs[s]["masks"].float()
            generator = torch.Generator().manual_seed(s)
            conditions = {"ideal": [evaluate_padded(mplc, masks, task)], "8-bit": [evaluate_padded(mplc, quantised(masks), task)],
                          "misaligned": [evaluate_padded(mplc, misaligned(masks, generator), task) for _ in range(draws)]}
            for cond, metrics in conditions.items():
                results[m.label][cond]["crosstalk"].append(float(np.mean([mt.crosstalk for mt in metrics])))
                results[m.label][cond]["efficiency"].append(float(np.mean([mt.efficiency for mt in metrics])))
    line = {cond: line_margins({label: list(zip(v[cond]["efficiency"], v[cond]["crosstalk"])) for label, v in results.items()},
                               methods) for cond in CONDITIONS}
    return {"seeds": seeds, "draws": draws, "results": results, "line": line}


def plot_robustness(robustness: dict, methods: list[Method], path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.8))
    labels = [m.label for m in methods]
    x = np.arange(len(labels))
    for a, key, title in [(ax[0], "crosstalk", "crosstalk with the error / without (lower is better)"),
                          (ax[1], "efficiency", "efficiency with the error / without (higher is better)")]:
        for j, cond in enumerate(["8-bit", "misaligned"]):
            values = [np.median(np.array(robustness["results"][l][cond][key]) / robustness["results"][l]["ideal"][key]) for l in labels]
            a.bar(x + (j - 0.5) * 0.38, values, width=0.36, label=cond, color=[m.colour for m in methods],
                  alpha=1.0 if j == 0 else 0.5, edgecolor="black", hatch="" if j == 0 else "//")
        a.axhline(1, color="grey", lw=1)
        a.set(title=title, xticks=x)
        a.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        a.grid(alpha=0.3, axis="y")
        a.legend(fontsize=8)
    runs = rl_runs(methods)
    for j, cond in enumerate(CONDITIONS):
        for k, m in enumerate(runs):
            v = less_crosstalk(robustness["line"][cond][m.label])
            pos = j + (k - (len(runs) - 1) / 2) * 0.25
            ax[2].scatter(pos + np.linspace(-0.05, 0.05, len(v)), v, color=m.colour, s=14, label=m.label if j == 0 else None)
            ax[2].hlines(np.nanmedian(v), pos - 0.1, pos + 0.1, color=m.colour, lw=2.5)
    ax[2].axhline(0, color="grey", lw=1)
    ax[2].set(title="Less crosstalk than the opponents' line (%),\nall designs with the same error", xticks=range(len(CONDITIONS)),
              xticklabels=CONDITIONS)
    ax[2].grid(alpha=0.3, axis="y")
    if runs:
        ax[2].legend(fontsize=7)
    fig.suptitle("Hardware errors (plan's C5): 8-bit phase (solid), +-1 px misaligned masks (hatched); medians", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def simulate(methods: list[Method], seed: int):
    """Propagate the problem's input modes through every method's saved masks (padded), on the CPU."""
    mplc, base = simulator(methods)
    task = problem(base, seed)
    ga_final = method(methods, "ga").designs[seed]["final"]["crosstalk_per_mode"]
    gallery = sorted({0, int(ga_final.argmax()), task.n_modes - 1})   # first, GA's worst and last mode
    results = {}
    for m in methods:
        masks = m.designs[seed]["masks"].float()
        psi = propagate_padded(mplc, masks, task)
        results[m.label] = {"colour": m.colour, "masks": masks.numpy(), "metrics": sorter_metrics(psi, task),
                            "outputs": psi[gallery].numpy(), "steers_ga": m.steers_ga}
        del psi
    return task, gallery, results


def channel_region(channels: np.ndarray, margin: int = 40) -> tuple[slice, slice]:
    """The part of the output plane around the output channels, where the interesting light is."""
    rows, cols = np.nonzero(channels)
    return (slice(max(rows.min() - margin, 0), rows.max() + margin), slice(max(cols.min() - margin, 0), cols.max() + margin))


def plot_problem_overview(task, seed: int, path: Path) -> None:
    inputs = crop(task.inputs.numpy())
    n = len(inputs)
    cols = int(np.ceil(np.sqrt(n * 1.6)))
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(18, 0.75 * 18 * rows / cols + 1))
    left, right = fig.subfigures(1, 2, width_ratios=[1.6, 1])
    axes = left.subplots(rows, cols)
    for k, a in enumerate(np.atleast_1d(axes).flat):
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
    steering = [l for l in labels if results[l]["steers_ga"]]
    n_planes = results["GA"]["masks"].shape[0]
    rows = len(labels) + len(steering)
    fig, ax = plt.subplots(rows, n_planes, figsize=(2.8 * n_planes + 1, 2.7 * rows), squeeze=False, layout="constrained")
    for i, label in enumerate(labels):
        for p in range(n_planes):
            ax[i, p].imshow(np.mod(results[label]["masks"][p], 2 * np.pi), cmap="gray", vmin=0, vmax=2 * np.pi)
            ax[i, p].set_title(f"{label}, plane {p + 1}", fontsize=8)
    for i, label in enumerate(steering, start=len(labels)):
        for p in range(n_planes):
            diff = np.angle(np.exp(1j * (results[label]["masks"][p] - results["GA"]["masks"][p])))
            image = ax[i, p].imshow(diff, cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
            ax[i, p].set_title(f"{label} - GA, plane {p + 1}", fontsize=8)
        fig.colorbar(image, ax=list(ax[i]), fraction=0.02, label="phase difference (rad)")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"Phase masks on problem {seed} (grey: 0 to 2pi); bottom rows: where the GA-based methods differ from plain GA",
                 fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
            mt = results[label]["metrics"]
            ax[row, col].set_title(f"{label}\ncrosstalk {100 * mt.crosstalk_per_mode[mode]:.2f}%, "
                                   f"efficiency {100 * mt.efficiency_per_mode[mode]:.1f}%", fontsize=7)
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


# ---------------------------------------------------------------- across sizes

def across_sizes(folders: list[Path], out: Path | None = None) -> Path:
    """gain_vs_size.png and analysis.log from comparisons made at several sizes (their comparison.pt)."""
    entries = []
    for folder in folders:
        c = torch.load(folder / "comparison.pt", weights_only=True)
        entries += [{"modes": c["modes"], "masks": c["masks"], "folder": folder.name, **run} for run in c["runs"]]
    if not entries:
        raise SystemExit("no RL runs in these comparisons")
    for e, adjusted in zip(entries, holm([e["p"] for e in entries])):
        e["holm_p"] = adjusted
        e["yes"] = bool(adjusted < SIGNIFICANCE and e["median"] > 0)
    sizes = sorted({(e["modes"], e["masks"]) for e in entries}, key=lambda s: (s[0] / s[1], s[0]))
    labels = list(dict.fromkeys(e["label"] for e in entries))
    out = out or run_folder(Path("outputs"), "method_comparison")

    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(sizes)), 5.5))
    for k, label in enumerate(labels):
        colour = RL_COLOURS[k % len(RL_COLOURS)]
        for i, e in enumerate([e for e in entries if e["label"] == label]):
            x = sizes.index((e["modes"], e["masks"])) + (k - (len(labels) - 1) / 2) * 0.22
            v = less_crosstalk(e["margins"])
            ax.scatter(x + np.linspace(-0.05, 0.05, len(v)), v, color=colour, s=10, alpha=0.4)
            ax.errorbar(x, less_crosstalk(e["median"]), yerr=[[less_crosstalk(e["median"]) - less_crosstalk(e["q1"])],
                                                              [less_crosstalk(e["q3"]) - less_crosstalk(e["median"])]],
                        fmt="o", ms=8, color=colour, capsize=4, label=label if i == 0 else None)
            if e["yes"]:
                ax.annotate("*", (x, less_crosstalk(e["q3"])), ha="center", va="bottom", fontsize=16, fontweight="bold")
    ax.axhline(0, color="grey", lw=1)
    ax.set(xticks=range(len(sizes)), ylabel="less crosstalk than the opponents' line (%)",
           title="Does RL's gain hold as the sorter gets harder?\nmedian and IQR over the test problems; * = yes (p < 0.01 after Holm)")
    ax.set_xticklabels([f"{n} modes\n{m} masks\n(modes/masks {n / m:.1f})" for n, m in sizes], fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gain_vs_size.png", dpi=150)
    plt.close(fig)

    rows = [[str(e["modes"]), str(e["masks"]), f"{e['modes'] / e['masks']:.1f}", e["label"], f"{e['below']}/{e['n']}",
             str(e["outside"]), f"{less_crosstalk(e['median']):+.1f} [{less_crosstalk(e['q1']):+.1f}, {less_crosstalk(e['q3']):+.1f}]",
             f"{e['p']:.3g}", f"{e['holm_p']:.3g}", "YES" if e["yes"] else "no", e["folder"]]
            for s in sizes for e in entries if (e["modes"], e["masks"]) == s]
    lines = ["GAIN ACROSS SIZES", ""] + key_values({"written": now(), "comparisons": " ".join(f.name for f in folders)}) + [""]
    lines += ["[definitions]",
              "less_crosstalk_pct: RL's crosstalk below the opponents' line at the same efficiency, median [IQR] over the test problems",
              f"better: Wilcoxon signed-rank p < {SIGNIFICANCE} after Holm over every row here, median > 0", ""]
    lines += ["[sizes]"] + table(["modes", "masks", "modes_per_mask", "method", "below_line", "outside",
                                  "less_crosstalk_pct median [IQR]", "wilcoxon_p", "holm_p", "better", "comparison"], rows)
    (out / "analysis.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------- main

def analyse(folders: list[Path], out: Path | None = None, problem_seed: int = 0, robustness_problems: int = 0) -> Path:
    """Compare every method found in `folders` (one size); write everything into `out` (default: a new
    outputs/method_comparison_<date_time>/). A single training run calls this on itself at its end."""
    methods = load_methods([Path(f) for f in folders])
    out = out or run_folder(Path("outputs"), "method_comparison")
    seeds = common_problems(methods)
    recomputed = robustness = None
    margins = line_margins(final_points(methods, seeds), methods) if seeds else {}
    stats = line_statistics(margins) if seeds else {}
    if seeds:
        if rl_runs(methods):
            plot_line(methods, seeds, margins, stats, out / "crosstalk_vs_light.png")
            plot_answer(methods, method(methods, "ga"), seeds, out / "answer_margins.png")
        plot_final_metrics(methods, seeds, out / "final_metrics.png")
        plot_trends(shown(methods), seeds, out / "trends_during_design.png")
        plot_behaviour(shown(methods), seeds, out / "controller_behaviour.png")
        if robustness_problems:
            robustness = robustness_test(methods, seeds[:robustness_problems])
            plot_robustness(robustness, methods, out / "robustness.png")
        if problem_seed in seeds:
            task, gallery, results = simulate(shown(methods), problem_seed)
            plot_problem_overview(task, problem_seed, out / "problem_overview.png")
            plot_masks(results, problem_seed, out / "masks_compared.png")
            plot_outputs(task, gallery, results, problem_seed, out / "outputs_compared.png")
            plot_matrices(results, problem_seed, out / "crosstalk_matrices.png")
            recomputed = {label: r["metrics"] for label, r in results.items()}
    runs = rl_runs(methods)
    if runs and not (len(runs) == 1 and out == runs[0].folder):   # a run's own folder has training_curves.png
        plot_training(methods, out / "training_progress.png")
    write_log(out / "analysis.log", methods, seeds, problem_seed, margins, stats, recomputed, robustness)
    n_modes, planes = size_of(methods)
    torch.save({"modes": n_modes, "masks": planes, "seeds": seeds,
                "runs": [{"label": label, "margins": margins[label], **s} for label, s in stats.items()]},
               out / "comparison.pt")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+",
                   help="train_rl_controller and tune_baselines run folders of one size (with --sizes: comparison folders)")
    p.add_argument("--sizes", action="store_true", help="the folders are comparisons at different sizes: draw gain_vs_size.png")
    p.add_argument("--problem", type=int, default=0, help="test problem for the problem pictures (0 = the authors' original)")
    p.add_argument("--robustness", type=int, default=0, metavar="N",
                   help="hardware-error test on the first N test problems (CPU, minutes per problem); 0 = off")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: a new outputs/method_comparison_<date_time>/)")
    args = p.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    if args.sizes:
        across_sizes(args.folders, args.out)
    else:
        analyse(args.folders, args.out, args.problem, args.robustness)


if __name__ == "__main__":
    main()
