"""How much does plain GA vary between problem instances, and where does it stall? (N=55, M=5)

Runs the authors' GA on several different 55-mode sorting problems ("instances") and records
the whole optimisation curve of each. Early stopping is off, so the curves show what happens
after the point where the old runs were cut off.

Instance 0 is the authors' original set of speckle patterns. Instance k > 0 is the same set
mixed with a random unitary matrix (`make_instance`, seed k). Seeds 1-10 are the development
set: they are used to choose T_max and the noise level, so the final evaluation must use
other seeds.

Everything goes into one folder, outputs/ga_instance_variation_<date_time>[_job<slurm id>]/:
  run.log                  every number from the run (nothing is printed to the console)
  instance<k>.pt           masks, traces and final metrics of instance k
  crosstalk_traces.png     all curves overlaid
The log is rewritten after every instance, so a run that stops early still leaves a valid log.

Examples:
    python ga_instance_variation.py                         # 11 instances, 2000 iterations
    python ga_instance_variation.py --seeds 0 1 --iterations 200
"""
from __future__ import annotations

import argparse
import os
import platform
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mplc.algorithms import GAConfig, run_ga
from mplc.optics import MPLC, SystemConfig
from mplc.sorter import DATA_PATH, SorterTask, evaluate_padded, load_speckle_sorter, make_instance
from run_comparison import git_commit, key_values, pct, run_folder, table

RUN_NAME = "ga_instance_variation"
TARGET_CROSSTALK = 0.05

RESULT_COLUMNS = [
    "instance", "kind", "iterations", "propagations", "crosstalk_pct", "unpadded_crosstalk_pct",
    "efficiency_pct", "worst_crosstalk_pct", "propagations_to_crosstalk_5pct", "wall_time_s",
]

DEFINITIONS = [
    "instance 0 = the authors' speckle set (original); instance k > 0 = that set mixed by a random unitary (seed k)",
    "crosstalk_pct, efficiency_pct, worst_crosstalk_pct: final values on a grid padded by 200 px per side (no FFT wrap-around)",
    "unpadded_crosstalk_pct: final crosstalk on the design grid itself, the number GA optimises (FFT wrap-around allowed)",
    "propagations_to_crosstalk_5pct: cost at the first trace point with unpadded crosstalk <= 5%; empty if never reached",
    "wall_time_s includes the padded checkpoint evaluations",
    "trace_unpadded / trace_padded: crosstalk in % along the run, one column per instance",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_PATH, help="downloaded automatically if missing")
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(11)), help="0 = original set")
    p.add_argument("--n-modes", type=int, default=55)
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--n-px", type=int, default=700)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--padded-every", type=int, default=100, help="iterations between padded evaluations")
    p.add_argument("--single", action="store_true", help="complex64 instead of complex128 (halves memory)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ---------------------------------------------------------------- one instance

def design_instance(seed: int, base_task: SorterTask, mplc: MPLC, cfg: GAConfig, padded_every: int) -> dict:
    """Run GA on one instance. Returns everything worth keeping as one record."""
    task = base_task if seed == 0 else make_instance(base_task, seed)

    padded_trace = []  # (iteration, padded crosstalk, padded efficiency)

    def record_padded(iteration: int, masks: torch.Tensor) -> None:
        if iteration % padded_every == 0:
            with mplc.uncounted():
                m = evaluate_padded(mplc, masks, task)
            padded_trace.append((iteration, m.crosstalk, m.efficiency))

    if mplc.device.type == "cuda":
        torch.cuda.synchronize(mplc.device)
    start = time.perf_counter()
    masks, history = run_ga(mplc, task, cfg, on_eval=record_padded)
    if mplc.device.type == "cuda":
        torch.cuda.synchronize(mplc.device)
    wall = time.perf_counter() - start

    with mplc.uncounted():
        final = evaluate_padded(mplc, masks, task)
    return {
        "instance": seed,
        "kind": "original" if seed == 0 else "mixed",
        "config": asdict(cfg),
        "masks": masks.float().cpu(),
        "history": history.as_dict(),
        "padded_trace": padded_trace,
        "final": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in asdict(final).items()},
        "unpadded_crosstalk": history.crosstalk[-1],
        "reached_5pct": history.propagations_to_reach(TARGET_CROSSTALK),
        "iterations_run": history.iterations_run,
        "propagations": history.propagations_total,
        "wall_time_s": wall,
    }


def result_row(r: dict) -> list[str]:
    final = r["final"]
    reached = r["reached_5pct"]
    return [
        str(r["instance"]), r["kind"], str(r["iterations_run"]), str(r["propagations"]),
        pct(final["crosstalk"]), pct(r["unpadded_crosstalk"]), pct(final["efficiency"]),
        pct(final["crosstalk_per_mode"].max().item()),
        "" if reached is None else str(reached), f"{r['wall_time_s']:.1f}",
    ]


# ---------------------------------------------------------------- log and figure

def summary_lines(records: list[dict]) -> list[str]:
    """Spread of the final crosstalk over the mixed instances, next to the original one."""
    mixed = [r for r in records if r["kind"] == "mixed"]
    if not mixed:
        return ["(no mixed instances yet)"]
    rows = []
    for name, values in [
        ("padded_crosstalk_pct", [100 * r["final"]["crosstalk"] for r in mixed]),
        ("unpadded_crosstalk_pct", [100 * r["unpadded_crosstalk"] for r in mixed]),
    ]:
        v = torch.tensor(values)
        q1, median, q3 = torch.quantile(v, torch.tensor([0.25, 0.5, 0.75])).tolist()
        rows.append([name, str(len(mixed)), f"{median:.3f}", f"{q3 - q1:.3f}", f"{v.min():.3f}", f"{v.max():.3f}"])
    return table(["quantity (mixed instances)", "n", "median", "iqr", "min", "max"], rows)


def trace_lines(records: list[dict], every: int) -> tuple[list[str], list[str]]:
    """Unpadded and padded crosstalk (%) every `every` iterations, one column per instance."""
    headers = ["iteration"] + [f"inst{r['instance']}" for r in records]

    unpadded_rows = []
    iterations = [i for i in records[0]["history"]["iteration"] if i % every == 0]
    for it in iterations:
        row = [str(it)]
        for r in records:
            h = r["history"]
            row.append(pct(h["crosstalk"][h["iteration"].index(it)]) if it in h["iteration"] else "")
        unpadded_rows.append(row)

    padded_rows = []
    for it in sorted({t[0] for r in records for t in r["padded_trace"]}):
        row = [str(it)]
        for r in records:
            match = [t[1] for t in r["padded_trace"] if t[0] == it]
            row.append(pct(match[0]) if match else "")
        padded_rows.append(row)
    return table(headers, unpadded_rows), table(headers, padded_rows)


def write_log(path: Path, run_info: dict, system: SystemConfig, cfg: GAConfig, records: list[dict],
              padded_every: int, files: list[str]) -> None:
    lines = ["GA INSTANCE VARIATION LOG", ""]
    lines += ["[run]"] + key_values(run_info) + [""]
    lines += ["[definitions]"] + DEFINITIONS + [""]
    lines += ["[system]"] + key_values(asdict(system)) + [""]
    lines += ["[ga_config]"] + key_values(asdict(cfg)) + [""]
    lines += ["[results]"] + table(RESULT_COLUMNS, [result_row(r) for r in records]) + [""]
    if records:
        lines += ["[summary]"] + summary_lines(records) + [""]
        unpadded, padded = trace_lines(records, padded_every)
        lines += ["[trace_unpadded]"] + unpadded + [""]
        lines += ["[trace_padded]"] + padded + [""]
    lines += ["[files]"] + files
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figure(records: list[dict], path: Path) -> None:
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


# ---------------------------------------------------------------- main

def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.complex64 if args.single else torch.complex128
    folder = run_folder(args.out_root, RUN_NAME)
    log_path = folder / "run.log"

    system = SystemConfig(n_px=args.n_px, n_planes=args.planes)
    cfg = GAConfig(iterations=args.iterations, early_stop=False)
    run_info = {
        "started": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "finished": "",
        "instances_completed": f"0 / {len(args.seeds)}",
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "host": platform.node(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "dtype": str(dtype).replace("torch.", ""),
        "N": args.n_modes,
        "M": args.planes,
        "instances": " ".join(map(str, args.seeds)),
    }

    base_task = load_speckle_sorter(args.data, args.n_modes, args.n_px, device, dtype)
    mplc = MPLC(system, device, dtype)
    records: list[dict] = []

    def log() -> None:
        files = sorted(p.name for p in folder.iterdir() if p != log_path)
        write_log(log_path, run_info, system, cfg, records, args.padded_every, files)

    log()
    try:
        for seed in args.seeds:
            record = design_instance(seed, base_task, mplc, cfg, args.padded_every)
            torch.save(record, folder / f"instance{seed}.pt")
            records.append(record)
            run_info["instances_completed"] = f"{len(records)} / {len(args.seeds)}"
            log()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        make_figure(records, folder / "crosstalk_traces.png")
    finally:
        run_info["finished"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log()


if __name__ == "__main__":
    main()
