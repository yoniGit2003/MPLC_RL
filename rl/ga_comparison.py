"""How a design compares with plain GA and with tuned GA: the yardsticks.

Margins over plain GA (reported for every design; the rewards crosstalk_keep_efficiency and beat_ga are
made of them). Each metric becomes a margin over GA, a log-ratio: > 0 better than GA, 0 equal, < 0 worse
(+0.01 is about 1% better):
  crosstalk        ln(C_GA / C)     final mode-average crosstalk (lower is better)
  efficiency       ln(E / E_GA)     final mode-average efficiency (higher is better)
  worst_crosstalk  ln(W_GA / W)     final crosstalk of the worst mode
  speed            the average over all pauses of ln(C_GA / C), each at equal design cost:
                   how far ahead of GA the design was along the whole run
The score of a design is its smallest margin. score >= 0 exactly when the design is at least as good
as GA on all four metrics. Maximising the score always pushes the weakest metric, so a gain on one
metric cannot be bought with a loss on another.

All values are padded (no FFT wrap-around). GA is described by a `GACurve`: its metrics at each pause
against design cost, read off (in log) at the design cost the other design had at its own pause.

Below tuned GA's curve (the question since 2026-12-04): `LightCurve`, the final crosstalk each constant
beta reaches against the light it delivers, and a design's margin below it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

METRICS = ("crosstalk", "efficiency", "worst_crosstalk", "speed")
CURVE_KEYS = ("crosstalk", "efficiency", "worst_crosstalk")   # what a trace records at every pause


@dataclass
class GACurve:
    """Plain GA's padded metrics at each pause, against design cost (propagations)."""
    propagations: list[float]
    crosstalk: list[float]
    efficiency: list[float]
    worst_crosstalk: list[float]

    @classmethod
    def from_trace(cls, trace: dict) -> GACurve:
        return cls(**{k: list(trace[k]) for k in ("propagations", *CURVE_KEYS)})

    @classmethod
    def average(cls, traces: list[dict]) -> GACurve:
        """Geometric mean of several plain-GA traces, which all pause at the same design costs."""
        mean = {k: np.exp(np.mean([np.log(t[k]) for t in traces], axis=0)).tolist() for k in CURVE_KEYS}
        return cls(propagations=list(traces[0]["propagations"]), **mean)

    def at(self, propagations: float) -> dict[str, float]:
        """GA's metrics at this design cost (interpolated between its pauses, in log)."""
        return {k: float(np.exp(np.interp(propagations, self.propagations, np.log(getattr(self, k)))))
                for k in CURVE_KEYS}


@dataclass
class LightCurve:
    """Tuned GA as a curve: the final crosstalk a constant beta reaches, against the light it delivers.

    Raising GA's beta lowers crosstalk and costs light, with no best value (job 1819), so any method can
    move along this curve by turning one dial. A design is better than tuned GA only if it lies *below*
    the curve: less crosstalk than the constant beta that delivers the same light. That is what
    `below` measures, ln(crosstalk of tuned GA at this efficiency / the design's crosstalk): > 0 below the
    curve, 0 on it (+0.01 is about 1% less crosstalk; times 10 / ln 10 for dB).

    Between the measured betas, ln(crosstalk) is interpolated linearly in ln(efficiency); outside them the
    end segments are extended. Where the curve bends below those straight lines the margin is overstated:
    job 1836 found such a bend between beta 1.75 and 2 on the development problems. So measure the curve
    densely where a design lands, and do not trust margins that rest on the extension.
    """
    betas: list[float]
    efficiency: list[float]   # in the order of `betas`
    crosstalk: list[float]

    @classmethod
    def from_designs(cls, finals: dict[float, list[dict]]) -> LightCurve:
        """From the final metrics of constant-beta GA designs, {beta: [final, ...]}; geometric means over problems."""
        betas = sorted(finals)
        mean = lambda key: [float(np.exp(np.mean([np.log(f[key]) for f in finals[b]]))) for b in betas]
        return cls(betas, mean("efficiency"), mean("crosstalk"))

    def below(self, efficiency: float, crosstalk: float) -> float:
        x, y = np.log(self.efficiency), np.log(self.crosstalk)
        order = np.argsort(x)
        x, y = x[order], y[order]
        e = math.log(efficiency)
        i = int(np.clip(np.searchsorted(x, e) - 1, 0, len(x) - 2))
        at = y[i] + (y[i + 1] - y[i]) / (x[i + 1] - x[i]) * (e - x[i])
        return float(at - math.log(crosstalk))


class MarginTracker:
    """A design's margins over GA, updated at every pause; used for the reward and the observation.

    `metrics` are the ones the score is taken over (the reward's metrics); all four are always computed.
    Before the first pause all margins are 0 (both designs start from the same flat masks).
    """

    def __init__(self, ga: GACurve, metrics: tuple[str, ...] = METRICS):
        self.ga = ga
        self.metrics = metrics
        self.speed_sum, self.pauses = 0.0, 0
        self.margins = {m: 0.0 for m in METRICS}

    def update(self, propagations: float, crosstalk: float, efficiency: float, worst_crosstalk: float) -> None:
        g = self.ga.at(propagations)
        self.pauses += 1
        self.speed_sum += math.log(g["crosstalk"] / crosstalk)
        self.margins = {
            "crosstalk": math.log(g["crosstalk"] / crosstalk),
            "efficiency": math.log(efficiency / g["efficiency"]),
            "worst_crosstalk": math.log(g["worst_crosstalk"] / worst_crosstalk),
            "speed": self.speed_sum / self.pauses,
        }

    @property
    def score(self) -> float:
        return min(self.margins[m] for m in self.metrics)


def margins(trace: dict, ga: GACurve) -> dict[str, float]:
    """Margins of a finished design over GA, from its trace (entry 0 = the start, before any pause)."""
    tracker = MarginTracker(ga)
    for p, c, e, w in zip(*(trace[k][1:] for k in ("propagations", *CURVE_KEYS))):
        tracker.update(p, c, e, w)
    return tracker.margins


def score(m: dict[str, float], metrics: tuple[str, ...] = METRICS) -> float:
    """The smallest margin: >= 0 exactly when the design is at least as good as GA on every one of `metrics`."""
    return min(m[k] for k in metrics)


# ---------------------------------------------------------------- finished designs (test records)

def complete_trace(record: dict) -> dict:
    """The record's trace with worst-mode crosstalk at every pause.

    Runs before 2026-11-26 (job 1355) recorded the worst mode only at the end, and runs before
    2026-11-30 recorded no fidelity during the design. Only the final values enter the margins, so
    they are used at every pause.
    """
    trace = dict(record["trace"])
    for key, final in [("worst_crosstalk", "worst_crosstalk"), ("fidelity", "loc_fidelity")]:
        if key not in trace:
            trace[key] = [record["final"][final]] * len(trace["crosstalk"])
    return trace


def margins_against(record: dict, ga_record: dict) -> dict[str, float]:
    """A finished design's margins over plain GA on the same problem."""
    return margins(complete_trace(record), GACurve.from_trace(complete_trace(ga_record)))


def margin_statistics(per_problem: list[dict[str, float]]) -> list[dict]:
    """Per metric (and the score): median, min and max margin, on how many problems it is >= 0, and a
    two-sided Wilcoxon signed-rank test of the margins against 0 (the plan asks for p < 0.01)."""
    from scipy.stats import wilcoxon

    out = []
    for name in [*METRICS, "score"]:
        values = np.array([score(m) if name == "score" else m[name] for m in per_problem])
        p = wilcoxon(values).pvalue if len(values) > 1 and np.any(values != 0) else float("nan")
        out.append({"metric": name, "median": float(np.median(values)), "min": float(values.min()),
                    "max": float(values.max()), "at_least": int((values >= 0).sum()), "n": len(values), "p": float(p)})
    return out


def holm(p_values: list[float]) -> list[float]:
    """Holm-corrected p-values (the plan's correction for testing several things at once); nan stays nan."""
    order = sorted((p, i) for i, p in enumerate(p_values) if not np.isnan(p))
    adjusted, running = [float("nan")] * len(p_values), 0.0
    for rank, (p, i) in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p))
        adjusted[i] = running
    return adjusted


def summary_table(per_problem: list[dict[str, float]], reference: str = "ga") -> tuple[list[str], list[list[str]]]:
    """margin_statistics as a text table."""
    rows = [[s["metric"], f"{s['median']:+.4f}", f"{s['min']:+.4f}", f"{s['max']:+.4f}", f"{s['at_least']}/{s['n']}", f"{s['p']:.3g}"]
            for s in margin_statistics(per_problem)]
    return [f"margin over {reference}", "median", "min", "max", f"problems_>=_{reference}", "wilcoxon_p"], rows


def verdict(per_problem: list[dict[str, float]], reference: str = "plain GA") -> list[str]:
    """The research question, problem by problem."""
    at_least = sum(score(m) >= 0 for m in per_problem)
    better = sum(score(m) >= 0 and max(m.values()) > 0 for m in per_problem)
    return [f"at least as good as {reference} on all four metrics: {at_least}/{len(per_problem)} problems",
            f"... and better on at least one of them: {better}/{len(per_problem)}"]
