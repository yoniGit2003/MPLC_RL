"""Design the speckle sorter with WFM and GA over a grid of mode and plane counts.

Everything goes into one folder, outputs/wfm_vs_ga_sorter_<date_time>[_job<slurm id>]/:
  run.log                  every number from the run (nothing is printed to the console)
  <method>_N<n>_M<m>.pt    masks, trace and final metrics of each design
  *.png                    figures, made at the end by analyse_wfm_vs_ga_sorter.py

The log has a fixed structure that depends only on the run. It is rewritten after every
design, so a run that stops early still leaves a valid log of what finished.

Uses: Stage A (job 289: the paper's grid, GA with early stop) and the map of the many-modes,
few-masks regime (which (N, M) are hard for GA?), with the RL runs' rules: --no-early-stop
--iterations 1500. N goes up to 78 (the 78-mode dataset); only the original set of modes (seed 0).

Examples (from the project root):
    python -m experiments.wfm_vs_ga_sorter                                 # Stage A grid (default)
    python -m experiments.wfm_vs_ga_sorter --modes 55 --planes 5           # one design per method
    python -m experiments.wfm_vs_ga_sorter --modes 28 55 78 --planes 3 4 5 --iterations 1500 --no-early-stop
"""
from __future__ import annotations

import argparse
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from experiments.analyse_wfm_vs_ga_sorter import make_figures
from mplc.algorithms import GAConfig, WFMConfig, run_ga, run_wfm
from mplc.optics import MPLC, SystemConfig
from mplc.run_log import git_commit, key_values, now, pct, run_folder, synchronize, table
from mplc.sorter import BASES_SIZE, DATA_PATH, History, SorterMetrics, SorterTask, evaluate_padded, load_speckle_sorter

RUN_NAME = "wfm_vs_ga_sorter"  # prefix of the output folder
DEFAULT_MODES = [3, 6, 10, 15, 21, 28, 36, 45, 55]
DEFAULT_PLANES = [3, 5]
TARGET_CROSSTALK = 0.05
SEED = 0  # designs are deterministic for now; the column exists so later seeded runs fit the same table
RUNNERS = {"WFM": (run_wfm, WFMConfig), "GA": (run_ga, GAConfig)}

RESULT_COLUMNS = [
    "method", "N", "M", "seed", "n_px", "iterations", "propagations",
    "crosstalk_pct", "efficiency_pct", "loc_fidelity_pct", "worst_crosstalk_pct", "worst_loc_fidelity_pct",
    "propagations_to_crosstalk_5pct", "wall_time_s",
]

DEFINITIONS = [
    "crosstalk_pct, efficiency_pct, loc_fidelity_pct: mode averages in %, evaluated on a grid padded by 200 px per side",
    "worst_crosstalk_pct, worst_loc_fidelity_pct: the single worst mode",
    "propagations: design cost; one propagation moves all modes across one gap between planes or through the lens",
    "propagations_to_crosstalk_5pct: cost at the first trace point with crosstalk <= 5% (unpadded); empty if never reached",
    "trace: metrics every eval_every iterations during the design, unpadded grid",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_PATH, help="downloaded automatically if missing")
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    p.add_argument("--modes", type=int, nargs="+", default=DEFAULT_MODES)
    p.add_argument("--planes", type=int, nargs="+", default=DEFAULT_PLANES)
    p.add_argument("--n-px", type=int, default=700)
    p.add_argument("--iterations", type=int, default=1000, help="upper limit; GA stops early once converged")
    p.add_argument("--no-early-stop", action="store_true", help="GA always runs all iterations (as in the RL runs)")
    p.add_argument("--algorithms", nargs="+", choices=list(RUNNERS), default=list(RUNNERS))
    p.add_argument("--single", action="store_true", help="complex64 instead of complex128 (halves memory)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ---------------------------------------------------------------- helpers

def first_modes(task: SorterTask, n: int) -> SorterTask:
    return SorterTask(inputs=task.inputs[:n], targets=task.targets[:n], channels=task.channels[:n])


def crop_centre(x: torch.Tensor, size: int) -> torch.Tensor:
    start = (x.shape[-1] - size) // 2
    return x[..., start:start + size, start:start + size]


def gallery_modes(n_modes: int) -> list[int]:
    """First, middle and last mode (0-based)."""
    return sorted({0, n_modes // 2, n_modes - 1})


# ---------------------------------------------------------------- one design

def design(method: str, mplc: MPLC, task: SorterTask, cfg, device: torch.device):
    run = RUNNERS[method][0]
    synchronize(device)
    start = time.perf_counter()
    masks, history = run(mplc, task, cfg)
    synchronize(device)
    wall = time.perf_counter() - start
    with mplc.uncounted():
        final = evaluate_padded(mplc, masks, task)
    return cfg, masks, history, final, wall


def result_row(method: str, n: int, m: int, n_px: int, history: History, final: SorterMetrics, wall: float) -> list[str]:
    reached = history.propagations_to_reach(TARGET_CROSSTALK)
    return [
        method, str(n), str(m), str(SEED), str(n_px), str(history.iterations_run), str(history.propagations_total),
        pct(final.crosstalk), pct(final.efficiency), pct(final.loc_fidelity),
        pct(final.crosstalk_per_mode.max().item()), pct(final.loc_fidelity_per_mode.min().item()),
        "" if reached is None else str(reached), f"{wall:.1f}",
    ]


# ---------------------------------------------------------------- log

def write_log(path: Path, run_info: dict, system: SystemConfig, configs: dict, rows: list[list[str]],
              reference: tuple[int, int], reference_runs: dict, files: list[str]) -> None:
    lines = ["WFM VS GA SORTER LOG", ""]

    lines += ["[run]"] + key_values(run_info) + [""]
    lines += ["[definitions]"] + DEFINITIONS + [""]

    sys_info = asdict(system)
    sys_info.pop("n_planes")  # varies over the grid, see [run]
    lines += ["[system]"] + key_values(sys_info) + [""]
    for method, cfg in configs.items():
        lines += [f"[{method.lower()}_config]"] + key_values(asdict(cfg)) + [""]

    lines += ["[results]"] + table(RESULT_COLUMNS, rows) + [""]

    n_ref, m_ref = reference
    lines += [f"[per_mode]  N={n_ref} M={m_ref}"]
    if reference_runs:
        headers = ["mode"]
        for method in reference_runs:
            headers += [f"{method}_crosstalk_pct", f"{method}_efficiency_pct", f"{method}_loc_fidelity_pct"]
        mode_rows = []
        for k in range(n_ref):
            row = [str(k + 1)]
            for _, final in reference_runs.values():
                row += [pct(final.crosstalk_per_mode[k].item()), pct(final.efficiency_per_mode[k].item()),
                        pct(final.loc_fidelity_per_mode[k].item())]
            mode_rows.append(row)
        lines += table(headers, mode_rows)
    lines += [""]

    for method, (history, _) in reference_runs.items():
        trace_rows = [
            [str(i), str(p), pct(c), pct(e), pct(f)]
            for i, p, c, e, f in zip(history.iteration, history.propagations, history.crosstalk,
                                     history.efficiency, history.loc_fidelity)
        ]
        lines += [f"[trace {method}]  N={n_ref} M={m_ref}"]
        lines += table(["iteration", "propagations", "crosstalk_pct", "efficiency_pct", "loc_fidelity_pct"], trace_rows)
        lines += [""]

    lines += ["[files]"] + files
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main

def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.complex64 if args.single else torch.complex128
    modes, planes = sorted(set(args.modes)), sorted(set(args.planes))
    reference = (modes[-1], planes[-1])
    folder = run_folder(args.out_root, RUN_NAME)
    log_path = folder / "run.log"

    configs = {m: RUNNERS[m][1](iterations=args.iterations) for m in args.algorithms}
    if args.no_early_stop and "GA" in configs:
        configs["GA"].early_stop = False
    total = len(modes) * len(planes) * len(args.algorithms)
    run_info = {
        "started": now(),
        "finished": "",
        "designs_completed": f"0 / {total}",
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "host": platform.node(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "dtype": str(dtype).replace("torch.", ""),
        "methods": " ".join(args.algorithms),
        "modes_N": " ".join(map(str, modes)),
        "planes_M": " ".join(map(str, planes)),
        "seed": str(SEED),
    }

    full_task = load_speckle_sorter(args.data, modes[-1], args.n_px, device, dtype)
    rows: list[list[str]] = []
    reference_runs: dict[str, tuple[History, SorterMetrics]] = {}
    system = SystemConfig(n_px=args.n_px, n_planes=planes[-1])

    def log(files: list[str]) -> None:
        write_log(log_path, run_info, system, configs, rows, reference, reference_runs, files)

    def saved_files() -> list[str]:
        return sorted(p.name for p in folder.iterdir() if p.name != log_path.name)

    log(saved_files())
    for m in planes:
        system_m = SystemConfig(n_px=args.n_px, n_planes=m)
        mplc = MPLC(system_m, device, dtype)
        for n in modes:
            task = first_modes(full_task, n)
            for method in args.algorithms:
                cfg, masks, history, final, wall = design(method, mplc, task, configs[method], device)
                row = result_row(method, n, m, args.n_px, history, final, wall)
                rows.append(row)

                record = {
                    "method": method, "n_modes": n, "n_planes": m, "seed": SEED,
                    "system": asdict(system_m), "config": asdict(cfg),
                    "masks": masks.float().cpu(),
                    "history": history.as_dict(),
                    "final": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in asdict(final).items()},
                    "row": dict(zip(RESULT_COLUMNS, row)),
                }
                if (n, m) == reference:
                    reference_runs[method] = (history, final)
                    idx = gallery_modes(n)
                    with mplc.uncounted():
                        outputs = mplc.propagate_through(task.inputs[idx], masks)
                    record["gallery"] = {
                        "modes": [i + 1 for i in idx],
                        "inputs": crop_centre(task.inputs[idx], BASES_SIZE).to(torch.complex64).cpu(),
                        "targets": crop_centre(task.targets[idx], BASES_SIZE).to(torch.complex64).cpu(),
                        "outputs": crop_centre(outputs, BASES_SIZE).to(torch.complex64).cpu(),
                        "channels": crop_centre(task.channels.sum(dim=0), BASES_SIZE).float().cpu(),
                    }
                torch.save(record, folder / f"{method.lower()}_N{n}_M{m}.pt")

                run_info["designs_completed"] = f"{len(rows)} / {total}"
                log(saved_files())

                del masks, history, final, record
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    try:
        make_figures(folder)
    finally:
        run_info["finished"] = now()
        log(saved_files())


if __name__ == "__main__":
    main()
