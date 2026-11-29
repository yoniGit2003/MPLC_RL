"""Read a ga_instance_variation run folder and answer: is the generator valid, how big is the
instance-to-instance noise, where does GA stall, and does the padded score keep improving?

Reads instance*.pt from the folder and writes, next to them:
  analysis.log            the answers, as text tables
  crosstalk_traces.png    all crosstalk curves overlaid (unpadded and padded)
  stall_analysis.png      remaining gain and padded / unpadded ratio along the run
ga_instance_variation.py calls this at the end of a run. Runs on any PC (CPU is fine, it only reads results):
    python -m experiments.analyse_ga_instance_variation outputs/ga_instance_variation

Definitions (c = crosstalk, c_final = its value at the last iteration):
  remaining gain at iteration t  =  c(t) / c_final - 1       (how much better it still got after t)
  settle point (x%)              =  first iteration with c(t) <= (1 + x%) * c_final
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mplc.run_log import key_values, table

TARGET_CROSSTALK = 0.05  # the plan's speed threshold: design cost to reach crosstalk <= 5%
GAIN_AT = [250, 500, 1000, 1500]  # iterations at which the remaining gain is reported
RATIO_AT = [100, 500, 1000, 1500, 2000]  # iterations at which padded / unpadded is reported


def load(folder: Path) -> list[dict]:
    files = sorted(folder.glob("instance*.pt"), key=lambda p: int(p.stem.removeprefix("instance")))
    return [torch.load(f, weights_only=True) for f in files]


def curves(record: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Iterations and crosstalk of the unpadded trace, then of the padded checkpoints."""
    h = record["history"]
    padded = np.array(record["padded_trace"])
    return np.array(h["iteration"]), np.array(h["crosstalk"]), padded[:, 0], padded[:, 1]


def settle_point(iterations: np.ndarray, c: np.ndarray, tolerance: float) -> int:
    return int(iterations[np.argmax(c <= (1 + tolerance) * c[-1])])


def remaining_gain(iterations: np.ndarray, c: np.ndarray, at: int) -> float:
    """c(at) / c_final - 1, or nan if the run never reached iteration `at`."""
    return float(c[iterations == at][0] / c[-1] - 1) if at in iterations else float("nan")


def median_row(rows: list[list[float]]) -> list[float]:
    """Median of each column, ignoring missing (nan) values; nan if a column has none."""
    columns = np.array(rows, dtype=float).T
    return [float(np.median(col[~np.isnan(col)])) if (~np.isnan(col)).any() else float("nan") for col in columns]


def percent(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{x:.1%}"


def spread(values: list[float]) -> list[str]:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return [f"{median:.3f}", f"{q3 - q1:.3f}", f"{(q3 - q1) / median:.1%}", f"{min(values):.3f}", f"{max(values):.3f}"]


def analyse(records: list[dict]) -> list[str]:
    """The text sections of analysis.log."""
    original = [r for r in records if r["kind"] == "original"]
    mixed = [r for r in records if r["kind"] == "mixed"]
    padded_final = {r["instance"]: 100 * r["final"]["crosstalk"] for r in records}
    unpadded_final = {r["instance"]: 100 * r["unpadded_crosstalk"] for r in records}
    lines: list[str] = []

    lines += ["[validity]  are the mixed instances as hard as the original? (final padded crosstalk, %)"]
    rows = [[str(r["instance"]), r["kind"], f"{padded_final[r['instance']]:.3f}",
             "" if r["kind"] == "original" else f"{padded_final[r['instance']] / padded_final[original[0]['instance']] - 1:+.1%}"]
            for r in records] if original else []
    lines += table(["instance", "kind", "padded_crosstalk_pct", "vs_original"], rows) + [""]

    if mixed:
        lines += ["[spread]  over the mixed instances (relative_iqr = iqr / median)"]
        rows = [[name] + spread([values[r["instance"]] for r in mixed])
                for name, values in [("padded_crosstalk_pct", padded_final), ("unpadded_crosstalk_pct", unpadded_final)]]
        lines += table(["quantity", "median", "iqr", "relative_iqr", "min", "max"], rows) + [""]

    stall_rows, gain_rows = [], []
    for r in records:
        it, c, pit, pc = curves(r)
        stall_rows.append([settle_point(it, c, 0.05), settle_point(it, c, 0.01),
                           settle_point(pit, pc, 0.05), settle_point(pit, pc, 0.01)])
        gain_rows.append([remaining_gain(it, c, t) for t in GAIN_AT] + [remaining_gain(pit, pc, t) for t in GAIN_AT[1:]])
    lines += ["[stall]  iteration after which the crosstalk is within 5% / 1% of its final value"]
    headers = ["instance", "unpadded_5pct", "unpadded_1pct", "padded_5pct", "padded_1pct"]
    rows = [[str(r["instance"])] + [str(v) for v in s] for r, s in zip(records, stall_rows)]
    if mixed:
        rows.append(["median_mixed"] + [f"{v:.0f}" for v in median_row([s for r, s in zip(records, stall_rows) if r["kind"] == "mixed"])])
    lines += table(headers, rows) + [""]

    if mixed:
        lines += ["[remaining_gain]  how much better GA still got after iteration t (c(t) / c_final - 1), median over mixed instances"]
        headers = ["quantity"] + [f"t={t}" for t in GAIN_AT]
        median_gain = median_row([g for r, g in zip(records, gain_rows) if r["kind"] == "mixed"])
        rows = [["unpadded"] + [percent(g) for g in median_gain[:len(GAIN_AT)]],
                ["padded", "n/a"] + [percent(g) for g in median_gain[len(GAIN_AT):]]]
        lines += table(headers, rows) + [""]

    lines += ["[padded_vs_unpadded]  padded / unpadded crosstalk, median over mixed instances (1 = no wrap-around benefit)"]
    ratios = []
    for t in RATIO_AT:
        values = []
        for r in mixed:
            it, c, pit, pc = curves(r)
            if t in pit and t in it:
                values.append(pc[pit == t][0] / c[it == t][0])
        ratios.append([str(t), f"{np.median(values):.2f}" if values else "n/a"])
    lines += table(["iteration", "padded_over_unpadded"], ratios)
    return lines


def plot_traces(records: list[dict], path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in records:
        original = r["kind"] == "original"
        style = dict(color="tab:red" if original else "tab:blue", alpha=1.0 if original else 0.5,
                     lw=2 if original else 1, label="original set" if original else None)
        h = r["history"]
        left.plot(h["propagations"], [100 * c for c in h["crosstalk"]], **style)
        right.plot([t[0] for t in r["padded_trace"]], [100 * t[1] for t in r["padded_trace"]], **style)
    left.set(title="Crosstalk during design (unpadded)", xlabel="design cost (propagations)", ylabel="average crosstalk (%)", yscale="log")
    right.set(title="Crosstalk at checkpoints (padded)", xlabel="iteration", ylabel="average crosstalk (%)", yscale="log")
    left.axhline(100 * TARGET_CROSSTALK, color="grey", ls="--", lw=0.8)
    for ax in (left, right):
        ax.grid(alpha=0.3)
    if any(r["kind"] == "original" for r in records):
        left.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_stall(records: list[dict], path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in records:
        original = r["kind"] == "original"
        style = dict(color="tab:red" if original else "tab:blue", alpha=1.0 if original else 0.5, lw=2 if original else 1)
        it, c, pit, pc = curves(r)
        left.plot(it, np.maximum(c / c[-1] - 1, 1e-4), **style)
        right.plot(pit, pc / np.interp(pit, it, c), **style)
    left.set(title="Remaining gain (unpadded)", xlabel="iteration", ylabel="c(t) / c_final - 1", yscale="log")
    right.set(title="Padded / unpadded crosstalk", xlabel="iteration", ylabel="ratio")
    for ax in (left, right):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyse_folder(folder: Path) -> None:
    """Write analysis.log and the figures of one ga_instance_variation run folder."""
    records = load(folder)
    if not records:
        return
    header = ["ANALYSIS OF " + folder.name, ""] + key_values({"instances": len(records), "iterations": records[0]["iterations_run"]}) + [""]
    (folder / "analysis.log").write_text("\n".join(header + analyse(records)) + "\n", encoding="utf-8")
    plot_traces(records, folder / "crosstalk_traces.png")
    plot_stall(records, folder / "stall_analysis.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a ga_instance_variation_* run folder")
    analyse_folder(parser.parse_args().folder)


if __name__ == "__main__":
    main()
