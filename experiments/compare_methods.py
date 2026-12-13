"""Compare the design methods at one size, on the same test problems: WFM, vanilla GD, plain GA, tuned GA at
its dial settings, and GA steered by RL. With --sizes, gather such comparisons across sizes.

    python -m experiments.compare_methods outputs/<rl run> [outputs/<rl run 2> ...] [outputs/<baselines run>]
    python -m experiments.compare_methods ... --problem 203        # problem pictures for test problem 203 (default 0)
    python -m experiments.compare_methods ... --robustness 11      # hardware-error test on 11 problems (CPU, minutes each)
    python -m experiments.compare_methods --sizes outputs/<comparison 1> outputs/<comparison 2> ...   # across sizes

Where the designs come from (each folder holds test_<method>_seed<k>.pt; all folders must be of one size):
  train_rl_controller.py runs   wfm, ga, rl (each run's controller is one method, named after its reward;
                                "no retraining" when it is a network trained at another size: --init-policy --rounds 0)
  baselines.py runs             gd, tuned-ga-b<beta> (points of GA's dial), schedule-<knobs> (the ablation variants)
Plain GA and WFM are taken from the first folder that has them. Only test problems that every method has
are compared (paired design).

The verdict (the sorter plan in CLAUDE.md): **less crosstalk** at the same design cost, problem by problem.
Crosstalk is what a sorter is for, so it alone decides; efficiency is reported beside it and flagged only
when a lot of light was given away. For an RL run against one other method, on the common test problems:
  crosstalk   margin = ln(their crosstalk / RL's); better when the median is > 0 and the Wilcoxon
              signed-rank p < 0.01, Holm-corrected over that RL run's comparisons with the methods in
              use (one question: is it better than all of them?). Shown as a gain in dB (10 log10 of the
              ratio) and as "% less crosstalk".
  efficiency  margin = ln(RL's efficiency / theirs), shown as "% more light"; a small loss is no failure,
              and the log only warns when the median loss is worse than EFFICIENCY_FLAG (10%).
RL is "better" than a method when it has clearly less crosstalk, and "better than all" when that holds
against every method in use (another controller is compared too, but is not one of them). Worst-mode
crosstalk, fidelity and speed are measured and shown everywhere, but decide nothing.

Writes outputs/comparison/<N>modes_<M>masks/ (or --out); with --sizes, outputs/comparison/across_sizes/:
  analysis.log               every number: sources, summary per method, every design, the verdict against each
                             method, the measuring-cost check, all four margins over plain GA, behaviour, robustness
  comparison.pt              the size and each RL run's margins, for --sizes
  crosstalk_vs_light.png     THE answer: crosstalk and efficiency of every method on every test problem
  gain_vs_plain_ga.png       every controller and ablation against plain GA, in dB: which knob did the work,
                             and (with a controller from another size) how much transfers
  answer_margins.png         all four margins over plain GA, per problem (the extras, not the verdict)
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

from mplc.algorithms import GAConfig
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
ABLATIONS = {      # experiments/baselines.py: the controller's own path with only some knobs replayed
    "schedule-step": ("GA + RL's step path", "tab:pink"),
    "schedule-beta": ("GA + RL's beta path", "tab:olive"),
    "schedule-beta-gamma": ("GA + RL's beta and gamma paths", "tab:gray"),
    "schedule-interventions": ("GA + RL's WFM sweeps", "tab:cyan"),
    "schedule-beta-interventions": ("GA + RL's beta path and WFM sweeps", "tab:purple"),
    "schedule-all": ("GA + RL's whole path", "tab:brown"),
}
AUTHORS_BETA = 2.0
RL_LABELS = {"crosstalk_keep_efficiency": "crosstalk, efficiency kept", "crosstalk": "crosstalk only",
             "beat_ga": "beat GA on all four", "below_curve": "below tuned GA's curve"}   # what it was trained for
RL_COLOURS = ["tab:blue", "tab:cyan", "tab:brown", "tab:olive"]
INTERVENTIONS = PERTURBATIONS[1:]
FINALS = [("crosstalk", "final crosstalk (%)", True), ("efficiency", "efficiency (%)", False),
          ("worst_crosstalk", "worst-mode crosstalk (%)", True), ("loc_fidelity", "fidelity (%)", False)]
SIGNIFICANCE = 0.01                # the plan's p < 0.01; between 0.001 and this: borderline, 30 test problems
BORDERLINE = 0.001
EFFICIENCY_FLAG = 10.0             # % less light than the other method before the log warns about it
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
        """It designs with GA under a rule or a controller, so its knob settings were recorded."""
        return self.key in (TUNED, "rl") or self.key in ABLATIONS


def folder_setup(folder: Path) -> tuple[dict, dict | None]:
    """A run folder's settings, and a training run's state (None for baselines runs)."""
    if (folder / "checkpoint.pt").exists():
        state = torch.load(folder / "checkpoint.pt", weights_only=True)["state"]
        return {"reward": "crosstalk", **state["args"]}, state   # runs before --reward existed trained on crosstalk
    for name in ("settings.pt", "state.pt"):                     # state.pt: folders written before 2026-11-30
        if (folder / name).exists():
            return torch.load(folder / name, weights_only=True)["args"], None
    raise SystemExit(f"{folder} has no checkpoint.pt or settings.pt, so the size of its designs is unknown")


def load_methods(folders: list[Path]) -> list[Method]:
    baselines: dict[str, Method] = {}
    tuned: dict[float, Method] = {}
    ablations: list[Method] = []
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
        for key, (label, colour) in ABLATIONS.items():
            if key in designs:
                ablations.append(Method(key, label, colour, folder, designs[key], setup))
        for key in designs:
            if key.startswith(TUNED):
                beta = float(key.removeprefix(f"{TUNED}-b")) if key != TUNED else AUTHORS_BETA   # runs before the dial settings
                tuned.setdefault(beta, Method(TUNED, f"Tuned GA, beta {beta:g}", "", folder, designs[key], setup, beta=beta))
        if "rl" in designs:
            label = f"RL+GA ({RL_LABELS.get(setup['reward'], setup['reward'])})"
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
    return [baselines[k] for k in BASELINES if k in baselines] + dial + ablations + controllers


def common_problems(methods: list[Method]) -> list[int]:
    return sorted(set.intersection(*(set(m.designs) for m in methods)))


def method(methods: list[Method], key: str) -> Method | None:
    return next((m for m in methods if m.key == key), None)


def judged_methods(methods: list[Method]) -> list[Method]:
    """What we are asking about: the controllers, and the ablations of a controller's own path."""
    return [m for m in methods if m.key == "rl" or m.key in ABLATIONS]


def methods_in_use(methods: list[Method]) -> list[Method]:
    """The methods someone would actually use today; only these decide "better than all"."""
    return [m for m in methods if m.key != "rl" and m.key not in ABLATIONS]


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


def less_crosstalk(margin):
    """A crosstalk margin as '% less crosstalk' (margin 0.1 = 9.5% less); a number in, a number out."""
    value = 100 * (1 - np.exp(-np.asarray(margin, dtype=float)))
    return float(value) if value.ndim == 0 else value


def more_efficiency(margin):
    """An efficiency margin as '% more light' (margin 0.1 = 10.5% more); > 0 means RL has more."""
    value = 100 * (np.exp(np.asarray(margin, dtype=float)) - 1)
    return float(value) if value.ndim == 0 else value


def db_gain(margin):
    """A crosstalk margin in dB (margin 0.1 = 0.43 dB less crosstalk): how optics people read it."""
    value = 10 * np.asarray(margin, dtype=float) / math.log(10)
    return float(value) if value.ndim == 0 else value


def db_level(fraction):
    """A crosstalk (or efficiency) fraction in dB: 2.05% -> -16.9 dB."""
    value = 10 * np.log10(np.clip(np.asarray(fraction, dtype=float), 1e-12, None))
    return float(value) if value.ndim == 0 else value


def percent_axis(ax) -> None:
    """A second scale on the right of a dB axis, in % less crosstalk."""
    ax.secondary_yaxis("right", functions=(lambda d: 100 * (1 - 10 ** (-np.asarray(d) / 10)),
                                           lambda p: -10 * np.log10(np.clip(1 - np.asarray(p) / 100, 1e-6, None)))
                       ).set_ylabel("= % less crosstalk", fontsize=8)


def db_axis(ax) -> None:
    """A second scale on the right of a crosstalk-in-% axis, in dB (linear: dB is log10 rescaled)."""
    second = ax.secondary_yaxis("right", functions=(lambda p: 10 * np.log10(np.clip(np.asarray(p), 1e-9, None) / 100),
                                                    lambda d: 100 * 10 ** (np.asarray(d) / 10)))
    second.set_yscale("linear")
    second.set_ylabel("dB", fontsize=8)


# ---------------------------------------------------------------- the verdict: less crosstalk, efficiency not worse

def pair_margins(a: Method, b: Method, seeds: list[int]) -> dict[str, list[float]]:
    """`a`'s margins over `b` on every problem, for each metric: > 0 = a is better (log-ratios)."""
    out = {"crosstalk": [], "efficiency": []}
    for s in seeds:
        fa, fb = a.designs[s]["final"], b.designs[s]["final"]
        out["crosstalk"].append(math.log(fb["crosstalk"] / fa["crosstalk"]))
        out["efficiency"].append(math.log(fa["efficiency"] / fb["efficiency"]))
    return out


def signed_rank(values: list[float]) -> tuple[float, float, float, float, float]:
    """median, lower and upper quartile, the Wilcoxon p against 0, and how many values are > 0."""
    from scipy.stats import wilcoxon

    v = np.array(values, dtype=float)
    p = float(wilcoxon(v).pvalue) if len(v) > 1 and np.any(v != 0) else math.nan
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return float(q2), float(q1), float(q3), p, int((v > 0).sum())


def comparison(a: Method, b: Method, seeds: list[int]) -> dict:
    """`a` against `b` by the sorter's rule: clearly less crosstalk, and efficiency not worse."""
    margins = pair_margins(a, b, seeds)
    out = {"method": a.label, "against": b.label, "n": len(seeds)}
    for key, values in margins.items():
        median, q1, q3, p, better = signed_rank(values)
        out[key] = {"values": values, "median": median, "q1": q1, "q3": q3, "p": p, "better": better}
    return out


def judge(result: dict) -> dict:
    """Fill in the verdict of one comparison, once its crosstalk p has been Holm-corrected.

    Crosstalk alone decides. Efficiency is reported, and flagged only when a lot of light was given away.
    """
    crosstalk, efficiency = result["crosstalk"], result["efficiency"]
    result["better"] = bool(crosstalk["median"] > 0 and crosstalk["holm_p"] < SIGNIFICANCE)
    result["efficiency_flagged"] = bool(more_efficiency(efficiency["median"]) < -EFFICIENCY_FLAG)
    result["borderline"] = bool(BORDERLINE < crosstalk["p"] < SIGNIFICANCE)
    return result


def verdicts(methods: list[Method], seeds: list[int]) -> list[dict]:
    """Every judged method (controller or ablation) against every other method.

    The Holm correction is per question. "Is this controller better than all the methods in use?" is one
    question, so its p-values are corrected together: one controller against each method in use. A
    comparison with another controller or ablation is a question of its own (which of the two is better),
    so its p stands uncorrected. Until 2026-12-03 every pair in the table was corrected together (~40),
    and with 11 test problems, whose smallest possible p is 2 / 2**11 = 0.00098, nothing could pass.
    """
    in_use = methods_in_use(methods)
    results = []
    for m in judged_methods(methods):
        family = [comparison(m, o, seeds) for o in in_use]
        for r, adjusted in zip(family, holm([r["crosstalk"]["p"] for r in family])):
            r["crosstalk"]["holm_p"], r["family"] = adjusted, len(family)
        others = [comparison(m, o, seeds) for o in judged_methods(methods) if o is not m]
        for r in others:
            r["crosstalk"]["holm_p"], r["family"] = r["crosstalk"]["p"], 1
        results += [judge(r) for r in family + others]
    return results


def smallest_p(n_problems: int) -> float:
    """The smallest two-sided Wilcoxon signed-rank p that `n_problems` can give (every problem on one side)."""
    return 2.0 / 2 ** n_problems


def against_others(results: list[dict], label: str, rl_labels: set[str]) -> list[dict]:
    """This RL run's comparisons with the methods in use (another RL run is shown but is not a rival)."""
    return [r for r in results if r["method"] == label and r["against"] not in rl_labels]


def best_opponent(results: list[dict], label: str, rl_labels: set[str]) -> dict | None:
    """The comparison with whichever method in use is hardest for this RL run to beat on crosstalk."""
    mine = against_others(results, label, rl_labels)
    return min(mine, key=lambda r: r["crosstalk"]["median"]) if mine else None


def beats_everything(results: list[dict], label: str, rl_labels: set[str]) -> bool:
    mine = against_others(results, label, rl_labels)
    return bool(mine) and all(r["better"] for r in mine)


def measuring_cost(m: Method, ga: Method, seeds: list[int]) -> tuple[float, float]:
    """RL's padded measurements during a design as a fraction of the budget (each counted as planes + 1
    propagations on the padded grid), and how much plain GA lowers its crosstalk over that last fraction
    of its budget (median log-ratio over the problems)."""
    n_px, planes = m.setup["n_px"], m.setup["planes"]
    per_measurement = (planes + 1) * ((n_px + 2 * PAD) / n_px) ** 2
    fractions, gains = [], []
    for s in seeds:
        budget = ga.designs[s]["propagations"]
        record = m.designs[s]
        measurements = record.get("padded_evaluations") or len(record["trace"]["propagations"])
        x = measurements * per_measurement / budget
        t = complete_trace(ga.designs[s])
        fractions.append(x)
        gains.append(math.log(float(on_grid(t, "crosstalk", np.array([budget * (1 - x)]))[0]) / t["crosstalk"][-1]))
    return float(np.median(fractions)), float(np.median(gains))


# ---------------------------------------------------------------- log

def answer_lines(methods: list[Method], reference: Method, seeds: list[int]) -> list[str]:
    """Every RL run against `reference` on every metric: margin statistics with Holm correction, and the verdict."""
    stats = {m.label: margin_statistics([margins_against(m.designs[s], reference.designs[s]) for s in seeds])
             for m in judged_methods(methods)}
    adjusted = iter(holm([s["p"] for rows in stats.values() for s in rows]))
    lines = []
    for m in judged_methods(methods):
        rows = [[s["metric"], f"{s['median']:+.4f}", f"{s['min']:+.4f}", f"{s['max']:+.4f}", f"{s['at_least']}/{s['n']}",
                 f"{s['p']:.3g}", f"{next(adjusted):.3g}"] for s in stats[m.label]]
        lines += [f"{m.label} against {reference.label}"]
        lines += table([f"margin over {reference.key}", "median", "min", "max", f"problems_>=_{reference.key}",
                        "wilcoxon_p", "holm_p"], rows)
        lines += verdict([margins_against(m.designs[s], reference.designs[s]) for s in seeds], reference.label) + [""]
    return lines


def verdict_lines(methods: list[Method], seeds: list[int], results: list[dict]) -> list[str]:
    ga = method(methods, "ga")
    rl_labels = {m.label for m in judged_methods(methods)}
    rows = []
    for r in results:
        c, e = r["crosstalk"], r["efficiency"]
        rows.append([r["method"], r["against"] + ("  (another controller)" if r["against"] in rl_labels else ""),
                     f"{db_gain(c['median']):+.2f} [{db_gain(c['q1']):+.2f}, {db_gain(c['q3']):+.2f}]",
                     f"{less_crosstalk(c['median']):+.1f}", f"{c['better']}/{r['n']}", f"{c['p']:.3g}",
                     f"{c['holm_p']:.3g}", f"{more_efficiency(e['median']):+.1f}", f"{e['better']}/{r['n']}",
                     f"{e['p']:.3g}", "BETTER" if r["better"] else "no"])
    lines = table(["method", "against", "less_crosstalk_db median [IQR]", "less_crosstalk_pct", "problems_less",
                   "crosstalk_wilcoxon_p", "crosstalk_holm_p", "more_efficiency_pct", "problems_more",
                   "efficiency_wilcoxon_p", "verdict"], rows) + [""]
    lines += [f"crosstalk_holm_p: corrected over one method's comparisons with the methods in use "
              f"({len(methods_in_use(methods))} here); against another controller it is the plain p. "
              f"{len(seeds)} problems can give p = {smallest_p(len(seeds)):.3g} at best", ""]
    if smallest_p(len(seeds)) * len(methods_in_use(methods)) >= SIGNIFICANCE:
        lines += [f"WARNING: with {len(seeds)} problems and {len(methods_in_use(methods))} methods in use no result can reach "
                  f"p < {SIGNIFICANCE} after the correction, however clear: more test problems are needed", ""]
    for m in judged_methods(methods):
        mine = against_others(results, m.label, rl_labels)
        lost = [r["against"] for r in mine if not r["better"]]
        lines += [f"{m.label}: better than ALL the methods in use" if beats_everything(results, m.label, rl_labels)
                  else f"{m.label}: not better than {', '.join(lost)}"]
        flagged = [f"{r['against']} ({more_efficiency(r['efficiency']['median']):+.1f}%)"
                   for r in mine if r["efficiency_flagged"]]
        if flagged:
            lines += [f"{m.label}: gave away more than {EFFICIENCY_FLAG:g}% of the light against {', '.join(flagged)} "
                      "- worth saying in the write-up, but crosstalk is what decides"]
        if any(r["borderline"] for r in mine):
            lines += [f"{m.label}: borderline against {', '.join(r['against'] for r in mine if r['borderline'])} "
                      f"(p between {BORDERLINE} and {SIGNIFICANCE}): repeat at this size with 30 test problems"]
        hardest = best_opponent(results, m.label, rl_labels)
        fraction, gain = measuring_cost(m, ga, seeds)
        lines += [f"{m.label}: measuring cost {100 * fraction:.2f}% of the budget; plain GA gains {db_gain(gain):.3f} dB in its "
                  f"last {100 * fraction:.2f}%; smallest crosstalk gain {db_gain(hardest['crosstalk']['median']):+.3f} dB "
                  f"(against {hardest['against']}) "
                  + ("> that: the measuring cost cannot change the verdict" if hardest["crosstalk"]["median"] > gain
                     else "is a loss, so the measuring cost changes nothing" if hardest["crosstalk"]["median"] <= 0
                     else "<= that: rerun the other methods with that extra budget before concluding")]
    return lines + [""]


def write_log(path: Path, methods: list[Method], seeds: list[int], problem_seed: int, results: list[dict],
              recomputed: dict | None, robustness: dict | None) -> None:
    ga = method(methods, "ga")
    n_modes, planes = size_of(methods)
    lines = ["METHOD COMPARISON", ""] + key_values({"written": now(), "modes": n_modes, "masks": planes,
                                                     "test_problems": " ".join(map(str, seeds)), "problems": len(seeds)}) + [""]
    lines += ["[definitions]",
              "all crosstalk/efficiency/fidelity numbers padded (no FFT wrap-around), in %, mode averages unless 'worst'",
              "crosstalk_db: the same crosstalk in dB, 10 log10 (a fraction of 2.05% is -16.9 dB); "
              "less_crosstalk_db: how much lower RL's crosstalk is than the other method's on the same problem "
              "(0.69 dB = 14.7% less); less_crosstalk_pct: the same as a percentage",
              "more_efficiency_pct: how much more light RL's design delivers than theirs (> 0 = RL has more)",
              "a row whose 'against' is another controller is shown for comparison only; it does not enter 'better than all'",
              f"verdict per pair: crosstalk alone decides - clearly less crosstalk (median > 0 and Holm-corrected "
              f"p < {SIGNIFICANCE}; the correction is over one method's comparisons with the methods in use). Efficiency is reported, and a median loss worse than {EFFICIENCY_FLAG:g}% is called out "
              "below the table; it is not a failure",
              "the other metrics (worst mode, fidelity, speed) are measured and shown but decide nothing",
              "margin over plain GA: log-ratio, > 0 = better; speed = average over all pauses of ln(C_GA / C) at "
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
        rows.append([m.label, median_iqr([r["final"]["crosstalk"] for r in d]),
                     median_iqr([db_level(r["final"]["crosstalk"]) for r in d], scale=1, digits=2)]
                    + [median_iqr([r["final"][k] for r in d]) for k, _, _ in FINALS if k != "crosstalk"]
                    + [median_iqr([r["propagations"] for r in d], scale=1, digits=0),
                       median_iqr(costs, scale=1, digits=0) + ("" if never is None else f" (never: {never})")])
    lines += ["[summary]  median [IQR] over the test problems"]
    lines += table(["method", "crosstalk_pct", "crosstalk_db", "efficiency_pct", "worst_crosstalk_pct", "fidelity_pct",
                    "propagations", "cost_to_ga_final"], rows) + [""]

    rows = []
    for s in seeds:
        for m in methods:
            r, f = m.designs[s], m.designs[s]["final"]
            mg = margins_against(r, ga.designs[s]) if m.padded_trace and m is not ga else None
            rows.append([str(s), m.label, pct(f["crosstalk"]), f"{db_level(f['crosstalk']):.2f}", pct(f["efficiency"]),
                         pct(f["worst_crosstalk"]), pct(f["loc_fidelity"]), str(r["propagations"])]
                        + ["" if mg is None else f"{mg[k]:+.4f}" for k in METRICS] + ["" if mg is None else f"{score(mg):+.4f}"])
    lines += ["[problems]  every design; margins over plain GA on the same problem"]
    lines += table(["seed", "method", "crosstalk_pct", "crosstalk_db", "efficiency_pct", "worst_crosstalk_pct",
                    "fidelity_pct", "propagations", *[f"margin_{k}" for k in METRICS], "score"], rows) + [""]

    if judged_methods(methods):
        lines += ["[verdict]  less crosstalk decides; efficiency is reported beside it"] + verdict_lines(methods, seeds, results)
        lines += ["[all four margins over plain GA]  measured, not the verdict"] + answer_lines(methods, ga, seeds)

    for m in [m for m in shown(methods) if m.steers_ga]:
        d = [m.designs[s] for s in seeds]
        behaviour = {f"{p} per design": f"{np.mean([r['interventions'].get(p, 0) for r in d]):.2f}" for p in INTERVENTIONS}
        # A knob's whole path, not its mean: a knob that falls and rises again averages back to its starting
        # value, so the mean alone hides every schedule the controller may have learned.
        for key, label, authors in [("step_scale", "step size (x authors')", 1.0), ("beta", "beta", GAConfig.beta),
                                    ("gamma", "gamma", GAConfig.gamma)]:
            paths = [np.array(r["settings"][key], dtype=float) for r in d]
            budget = [np.array(r["settings"]["budget_used"], dtype=float) for r in d]
            lowest = float(np.mean([p.min() for p in paths]))
            highest = float(np.mean([p.max() for p in paths]))
            at_lowest = float(np.mean([b[p.argmin()] for p, b in zip(paths, budget)]))
            at_highest = float(np.mean([b[p.argmax()] for p, b in zip(paths, budget)]))
            behaviour[f"{label}, authors' {authors:g}: start / lowest / highest / end"] = (
                f"{np.mean([p[0] for p in paths]):+.3f} / {lowest:+.3f} (at {at_lowest:.0%} of the budget) / "
                f"{highest:+.3f} (at {at_highest:.0%}) / {np.mean([p[-1] for p in paths]):+.3f}")
        focus = [f for r in d for f in r["settings"]["focus"]]
        behaviour["share of decisions with focus"] = f"{np.mean([f >= 0 for f in focus]):.3f}"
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
        lines += ["[robustness: the verdict redone]  every method with the same error, so the comparison stays fair"]
        lines += table(["condition", "method", "against", "less_crosstalk_db_median", "less_crosstalk_pct_median",
                        "problems_less", "more_efficiency_pct", "wilcoxon_p", "verdict"],
                       robustness_rows(robustness, methods)) + [""]

    if recomputed:
        rows = [[label, pct(mt.crosstalk), pct(mt.efficiency), pct(mt.crosstalk_per_mode.max().item()), pct(mt.loc_fidelity)]
                for label, mt in recomputed.items()]
        lines += [f"[problem {problem_seed}]  recomputed from the saved masks (padded); should match [problems]"]
        lines += table(["method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "fidelity_pct"], rows) + [""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- figures of the results

def plot_answer_summary(methods: list[Method], seeds: list[int], results: list[dict], path: Path) -> None:
    """The answer: the two numbers that decide it, and the whole picture problem by problem."""
    runs = judged_methods(methods)
    cols = 4
    rows = math.ceil((len(seeds) + 2) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.1 * rows), squeeze=False)

    # Panel 1: less crosstalk than each other method. Panel 2: the efficiency change against plain GA.
    others = methods_in_use(methods)
    a = axes[0, 0]
    for j, m in enumerate(runs):
        for k, o in enumerate(others):
            r = next(x for x in results if x["method"] == m.label and x["against"] == o.label)
            v = db_gain(r["crosstalk"]["values"])
            x = j + (k - (len(others) - 1) / 2) * 0.8 / max(len(others), 1)
            a.scatter(np.full(len(v), x), v, color=o.colour, s=12, zorder=3, label=o.label if j == 0 else None)
            a.hlines(db_gain(r["crosstalk"]["median"]), x - 0.05, x + 0.05, color=o.colour, lw=2.5, zorder=4)
    a.axhline(0, color="grey", lw=1)
    percent_axis(a)
    a.set(xticks=range(len(runs)), xlim=(-0.6, len(runs) - 0.4), ylabel="less crosstalk (dB)",
          title="Less crosstalk than each other method\n(dots: test problems; bar: median)")
    rl_labels = {m.label for m in runs}
    a.set_xticklabels([f"{m.label}\nbetter than all: {'YES' if beats_everything(results, m.label, rl_labels) else 'no'}"
                       for m in runs], fontsize=7)
    a.legend(fontsize=6)
    a.grid(alpha=0.3, axis="y")

    a = axes.flat[1]
    ga = method(methods, "ga")
    for j, m in enumerate(runs):
        r = next(x for x in results if x["method"] == m.label and x["against"] == ga.label)
        v = more_efficiency(r["efficiency"]["values"])
        a.scatter(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, color=m.colour, s=14, zorder=3)
        a.hlines(more_efficiency(r["efficiency"]["median"]), j - 0.25, j + 0.25, color=m.colour, lw=2.5, zorder=4)
    a.axhline(0, color="grey", lw=1)
    a.set(xticks=range(len(runs)), xlim=(-0.6, len(runs) - 0.4),
          title="Efficiency against plain GA (%)\n(reported; crosstalk is what decides)")
    a.set_xticklabels([m.label for m in runs], rotation=15, ha="right", fontsize=7)
    a.grid(alpha=0.3, axis="y")

    for i, s in enumerate(seeds):
        a = axes.flat[i + 2]
        for o in methods:
            f = o.designs[s]["final"]
            marker, size = ("*", 160) if o.key == "rl" else ("o", 28)
            a.scatter(100 * f["efficiency"], 100 * f["crosstalk"], marker=marker, s=size, color=o.colour,
                      edgecolor="black" if o.key == "rl" else "none", lw=0.6, zorder=4 if o.key == "rl" else 3, label=o.label)
        a.set(yscale="log", title=f"test problem {s}", xlabel="efficiency (%)", ylabel="crosstalk (%)")
        db_axis(a)
        a.grid(alpha=0.3, which="both")
    if seeds:
        axes.flat[2].legend(fontsize=6)
    for a in axes.flat[len(seeds) + 2:]:
        a.axis("off")
    n_modes, planes = size_of(methods)
    fig.suptitle(f"{n_modes} modes, {planes} masks: less crosstalk (down) without losing efficiency (right)?", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gains(methods: list[Method], results: list[dict], path: Path) -> None:
    """Every controller and ablation side by side: how much less crosstalk than plain GA each one reaches,
    and what share of the best one's gain it keeps. At one size this says which knob of a controller's
    path did the work; with a controller from another size among them, it is the transfer question."""
    runs = judged_methods(methods)
    if len(runs) < 2:
        return
    ga = method(methods, "ga")
    gains = {m.label: next(r for r in results if r["method"] == m.label and r["against"] == ga.label) for m in runs}
    best = max(db_gain(r["crosstalk"]["median"]) for r in gains.values())
    fig, ax = plt.subplots(figsize=(3.2 * len(runs) + 3, 5))
    for j, m in enumerate(runs):
        r = gains[m.label]
        v = db_gain(r["crosstalk"]["values"])
        median = db_gain(r["crosstalk"]["median"])
        ax.bar(j, median, color=m.colour, alpha=0.75, width=0.6)
        ax.scatter(np.full(len(v), j) + np.linspace(-0.18, 0.18, len(v)), v, color="black", s=12, zorder=3)
        share = f"\n{100 * median / best:.0f}% of the best" if best > 0 and median > 0 else ""
        ax.annotate(f"{median:+.2f} dB ({less_crosstalk(r['crosstalk']['median']):+.1f}%){share}", (j, median),
                    ha="center", va="bottom" if median >= 0 else "top", fontsize=9)
    ax.axhline(0, color="grey", lw=1)
    percent_axis(ax)
    ax.set(xticks=range(len(runs)), ylabel="less crosstalk than plain GA (dB)",
           title="Each controller against plain GA on the same test problems\n(bars: median; dots: problems)")
    ax.set_xticklabels([m.label for m in runs], rotation=15, ha="right", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_answer(methods: list[Method], reference: Method, seeds: list[int], path: Path) -> None:
    judged = judged_methods(methods)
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
        if key == "crosstalk":
            db_axis(ax)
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
    runs = [m for m in methods if m.key == "rl" and m.run.get("state", {}).get("history")]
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
    return {"seeds": seeds, "draws": draws, "results": results}


def robustness_rows(robustness: dict, methods: list[Method]) -> list[list[str]]:
    """The verdict redone per condition: each RL run against each other method, both with the same error."""
    rows = []
    for cond in CONDITIONS:
        for m in judged_methods(methods):
            mine = robustness["results"][m.label][cond]
            for o in methods:
                if o is m:
                    continue
                theirs = robustness["results"][o.label][cond]
                crosstalk = [math.log(b / a) for a, b in zip(mine["crosstalk"], theirs["crosstalk"])]
                efficiency = [math.log(a / b) for a, b in zip(mine["efficiency"], theirs["efficiency"])]
                median, _, _, p, better = signed_rank(crosstalk)
                rows.append([cond, m.label, o.label, f"{db_gain(median):+.2f}", f"{less_crosstalk(median):+.1f}",
                             f"{better}/{len(crosstalk)}", f"{more_efficiency(float(np.median(efficiency))):+.1f}",
                             f"{p:.3g}", "better" if median > 0 else "no"])
    return rows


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
    runs = judged_methods(methods)
    ga = method(methods, "ga")
    for j, cond in enumerate(CONDITIONS):
        for k, m in enumerate(runs):
            mine, theirs = robustness["results"][m.label][cond], robustness["results"][ga.label][cond]
            v = db_gain([math.log(b / a) for a, b in zip(mine["crosstalk"], theirs["crosstalk"])])
            pos = j + (k - (len(runs) - 1) / 2) * 0.25
            ax[2].scatter(pos + np.linspace(-0.05, 0.05, len(v)), v, color=m.colour, s=14, label=m.label if j == 0 else None)
            ax[2].hlines(np.nanmedian(v), pos - 0.1, pos + 0.1, color=m.colour, lw=2.5)
    ax[2].axhline(0, color="grey", lw=1)
    percent_axis(ax[2])
    ax[2].set(title="Less crosstalk than plain GA (dB),\nboth with the same error", xticks=range(len(CONDITIONS)),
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
    """gain_vs_size.png and analysis.log from comparisons made at several sizes (their comparison.pt).

    Each row is one RL run at one size, against whichever other method was hardest to beat on crosstalk there.
    """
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
    out = out or run_folder(Path("outputs"), "comparison/across_sizes")

    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(sizes)), 5.5))
    for k, label in enumerate(labels):
        colour = RL_COLOURS[k % len(RL_COLOURS)]
        for i, e in enumerate([e for e in entries if e["label"] == label]):
            x = sizes.index((e["modes"], e["masks"])) + (k - (len(labels) - 1) / 2) * 0.22
            v = db_gain(e["margins"])
            ax.scatter(x + np.linspace(-0.05, 0.05, len(v)), v, color=colour, s=10, alpha=0.4)
            ax.errorbar(x, db_gain(e["median"]), yerr=[[db_gain(e["median"] - e["q1"])], [db_gain(e["q3"] - e["median"])]],
                        fmt="o", ms=8, color=colour, capsize=4, label=label if i == 0 else None)
            if e["yes"]:
                ax.annotate("*", (x, db_gain(e["q3"])), ha="center", va="bottom", fontsize=16, fontweight="bold")
    ax.axhline(0, color="grey", lw=1)
    percent_axis(ax)
    ax.set(xticks=range(len(sizes)), ylabel="less crosstalk than the best other method (dB)",
           title="Does RL's gain hold as the sorter gets harder?\nmedian and IQR over the test problems; "
                 "* = clearly less crosstalk (p < 0.01 after Holm) with efficiency kept")
    ax.set_xticklabels([f"{n} modes\n{m} masks\n(modes/masks {n / m:.1f})" for n, m in sizes], fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gain_vs_size.png", dpi=150)
    plt.close(fig)

    rows = [[str(e["modes"]), str(e["masks"]), f"{e['modes'] / e['masks']:.1f}", e["label"], e["against"],
             f"{e['better']}/{e['n']}",
             f"{db_gain(e['median']):+.2f} [{db_gain(e['q1']):+.2f}, {db_gain(e['q3']):+.2f}]",
             f"{less_crosstalk(e['median']):+.1f}", f"{e['efficiency_change']:+.1f}", f"{e['p']:.3g}",
             f"{e['holm_p']:.3g}", "YES" if e["yes"] else "no", "yes" if e["beats_everything"] else "no", e["folder"]]
            for s in sizes for e in entries if (e["modes"], e["masks"]) == s]
    lines = ["GAIN ACROSS SIZES", ""] + key_values({"written": now(), "comparisons": " ".join(f.name for f in folders)}) + [""]
    lines += ["[definitions]",
              "against: the method that was hardest for this RL run to beat on crosstalk at that size",
              "less_crosstalk_db / _pct: how much lower RL's crosstalk is than that method's, median [IQR] over the test problems",
              "more_efficiency_pct: how much more light RL delivers than plain GA, median (reported, not a condition)",
              f"better: clearly less crosstalk (p < {SIGNIFICANCE} after Holm over every row here)", ""]
    lines += ["[sizes]"] + table(["modes", "masks", "modes_per_mask", "method", "hardest_to_beat", "problems_less",
                                  "less_crosstalk_db median [IQR]", "less_crosstalk_pct", "more_efficiency_pct",
                                  "wilcoxon_p", "holm_p", "better", "better_than_all", "comparison"], rows)
    (out / "analysis.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------- main

def analyse(folders: list[Path], out: Path | None = None, problem_seed: int = 0, robustness_problems: int = 0) -> Path:
    """Compare every method found in `folders` (one size); write everything into `out` (default: a new
    outputs/comparison/<N>modes_<M>masks/). A single training run calls this on itself at its end."""
    methods = load_methods([Path(f) for f in folders])
    out = out or run_folder(Path("outputs"), f"comparison/{size_of(methods)[0]}modes_{size_of(methods)[1]}masks")
    seeds = common_problems(methods)
    recomputed = robustness = None
    results = verdicts(methods, seeds) if seeds else []
    if seeds:
        if judged_methods(methods):
            plot_answer_summary(methods, seeds, results, out / "crosstalk_vs_light.png")
            plot_gains(methods, results, out / "gain_vs_plain_ga.png")
            plot_answer(methods, method(methods, "ga"), seeds, out / "answer_margins.png")
        plot_final_metrics(methods, seeds, out / "final_metrics.png")
        plot_trends(shown(methods), seeds, out / "trends_during_design.png")
        plot_behaviour(shown(methods), seeds, out / "controller_behaviour.png")
        if robustness_problems:
            robustness = robustness_test(methods, seeds[:robustness_problems])
            plot_robustness(robustness, methods, out / "robustness.png")
        if problem_seed in seeds:
            task, gallery, pictures = simulate(shown(methods), problem_seed)
            plot_problem_overview(task, problem_seed, out / "problem_overview.png")
            plot_masks(pictures, problem_seed, out / "masks_compared.png")
            plot_outputs(task, gallery, pictures, problem_seed, out / "outputs_compared.png")
            plot_matrices(pictures, problem_seed, out / "crosstalk_matrices.png")
            recomputed = {label: r["metrics"] for label, r in pictures.items()}
    runs = [m for m in methods if m.key == "rl"]
    if runs and not (len(runs) == 1 and out == runs[0].folder):   # a run's own folder has training_curves.png
        plot_training(methods, out / "training_progress.png")
    write_log(out / "analysis.log", methods, seeds, problem_seed, results, recomputed, robustness)
    n_modes, planes = size_of(methods)
    ga = method(methods, "ga")
    rl_labels = {m.label for m in judged_methods(methods)}
    runs = []
    for m in judged_methods(methods):
        hardest = best_opponent(results, m.label, rl_labels)
        against_ga = next(r for r in results if r["method"] == m.label and r["against"] == ga.label)
        runs.append({"label": m.label, "against": hardest["against"], "n": hardest["n"],
                     "margins": hardest["crosstalk"]["values"], "better": hardest["crosstalk"]["better"],
                     **{k: hardest["crosstalk"][k] for k in ("median", "q1", "q3", "p")},
                     "efficiency_change": more_efficiency(against_ga["efficiency"]["median"]),
                     "beats_everything": beats_everything(results, m.label, rl_labels)})
    torch.save({"modes": n_modes, "masks": planes, "seeds": seeds, "runs": runs}, out / "comparison.pt")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+",
                   help="train_rl_controller and baselines run folders of one size (with --sizes: comparison folders)")
    p.add_argument("--sizes", action="store_true", help="the folders are comparisons at different sizes: draw gain_vs_size.png")
    p.add_argument("--problem", type=int, default=0, help="test problem for the problem pictures (0 = the authors' original)")
    p.add_argument("--robustness", type=int, default=0, metavar="N",
                   help="hardware-error test on the first N test problems (CPU, minutes per problem); 0 = off")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: outputs/comparison/<N>modes_<M>masks/)")
    args = p.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    if args.sizes:
        across_sizes(args.folders, args.out)
    else:
        analyse(args.folders, args.out, args.problem, args.robustness)


if __name__ == "__main__":
    main()
