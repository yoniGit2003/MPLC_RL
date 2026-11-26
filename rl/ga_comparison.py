"""How a design compares with plain GA: the yardstick of the research question.

Research question: at the same design cost, can a controller that steers GA produce designs that are
at least as good as plain GA on every metric, and better on at least one?

Each metric becomes a margin over GA, a log-ratio: > 0 better than GA, 0 equal, < 0 worse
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


class MarginTracker:
    """A design's margins over GA, updated at every pause; used for the reward and the observation.

    Before the first pause all margins are 0 (both designs start from the same flat masks).
    """

    def __init__(self, ga: GACurve):
        self.ga = ga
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
        return min(self.margins.values())


def margins(trace: dict, ga: GACurve) -> dict[str, float]:
    """Margins of a finished design over GA, from its trace (entry 0 = the start, before any pause)."""
    tracker = MarginTracker(ga)
    for p, c, e, w in zip(*(trace[k][1:] for k in ("propagations", *CURVE_KEYS))):
        tracker.update(p, c, e, w)
    return tracker.margins


def score(m: dict[str, float]) -> float:
    """The smallest margin: >= 0 exactly when the design is at least as good as GA on every metric."""
    return min(m[k] for k in METRICS)
