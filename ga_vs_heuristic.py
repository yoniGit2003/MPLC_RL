"""Does steering GA with simple hand-written rules beat plain GA? (Stage B2, N=55, M=5)

Runs two controllers through the same environment (rl/env.py) on the same problems, at the
same number of GA iterations:
  plain       Action() every chunk: exactly the authors' GA
  heuristic   rl/heuristic.py: halve the step on a plateau, kick when the step is already small

Problems are the development instances (seeds 1-5 by default; see make_instance).

Everything goes into one folder, outputs/ga_vs_heuristic_<date_time>[_job<slurm id>]/:
  run.log                      every number from the run (nothing is printed to the console)
  <controller>_seed<k>.pt      per-chunk trace, decisions, final metrics and masks
  crosstalk_traces.png         padded crosstalk per chunk, both controllers, all problems
The log is rewritten after every episode, so a run that stops early still leaves a valid log.

Examples:
    python ga_vs_heuristic.py
    python ga_vs_heuristic.py --seeds 1 --iterations 100
"""
from __future__ import annotations

import argparse
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mplc.optics import MPLC, SystemConfig
from mplc.run_log import git_commit, key_values, now, pct, run_folder, synchronize, table
from mplc.sorter import DATA_PATH, SorterTask, load_speckle_sorter, make_instance
from rl.env import Action, EnvConfig, MPLCEnv
from rl.heuristic import HeuristicConfig, HeuristicController

RUN_NAME = "ga_vs_heuristic"
CONTROLLERS = ["plain", "heuristic"]

RESULT_COLUMNS = [
    "seed", "controller", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "loc_fidelity_pct",
    "iterations_to_plain_final", "propagations", "shrink_steps", "kicks", "reverts", "wall_time_s",
]

DEFINITIONS = [
    "all metrics are padded (no FFT wrap-around), measured after every chunk of GA iterations",
    "crosstalk_pct, efficiency_pct, loc_fidelity_pct: final mode averages in %; worst_crosstalk_pct: the worst mode",
    "iterations_to_plain_final: first chunk end where the crosstalk is <= plain GA's final crosstalk on the same seed",
    "propagations: design cost, including the interventions (kicks, reverts)",
    "shrink_steps, kicks, reverts: how often the heuristic took each decision",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_PATH, help="downloaded automatically if missing")
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="development instances")
    p.add_argument("--n-modes", type=int, default=55)
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--n-px", type=int, default=700)
    p.add_argument("--iterations", type=int, default=1500, help="T_max")
    p.add_argument("--chunk", type=int, default=25, help="K: GA iterations between decisions")
    p.add_argument("--single", action="store_true", help="complex64 instead of complex128 (halves memory)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ---------------------------------------------------------------- one episode

def run_episode(env: MPLCEnv, task: SorterTask, controller: str) -> dict:
    """One GA design of `task`, steered by `controller`. Returns everything worth keeping."""
    heuristic = HeuristicController() if controller == "heuristic" else None
    env.reset(task)
    trace = {"iteration": [0], "crosstalk": [env.metrics.crosstalk], "efficiency": [env.metrics.efficiency]}

    synchronize(env.mplc.device)
    start = time.perf_counter()
    done = False
    while not done:
        action = heuristic.act(env.observation_dict()) if heuristic else Action()
        _, _, done, info = env.step(action)
        trace["iteration"].append(info["iteration"])
        trace["crosstalk"].append(env.metrics.crosstalk)
        trace["efficiency"].append(env.metrics.efficiency)
    synchronize(env.mplc.device)

    final = env.metrics
    return {
        "controller": controller,
        "trace": trace,
        "decisions": heuristic.decisions if heuristic else {},
        "final": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in asdict(final).items()},
        "propagations": info["propagations"],
        "wall_time_s": time.perf_counter() - start,
        "masks": env.ga.masks.float().cpu(),
    }


def iterations_to_reach(trace: dict, crosstalk: float) -> int | None:
    for it, c in zip(trace["iteration"], trace["crosstalk"]):
        if c <= crosstalk:
            return it
    return None


def result_row(seed: int, r: dict, plain_final: float | None) -> list[str]:
    final, d = r["final"], r["decisions"]
    reached = iterations_to_reach(r["trace"], plain_final) if plain_final is not None else None
    return [
        str(seed), r["controller"], pct(final["crosstalk"]), pct(final["efficiency"]),
        pct(final["crosstalk_per_mode"].max().item()), pct(final["loc_fidelity"]),
        "" if reached is None else str(reached), str(r["propagations"]),
        str(d.get("shrink_step", "")), str(d.get("kick", "")), str(d.get("revert_to_best", "")),
        f"{r['wall_time_s']:.1f}",
    ]


# ---------------------------------------------------------------- log and figure

def summary_lines(records: dict) -> list[str]:
    """Heuristic against plain GA on the same seeds: relative change of the final numbers (negative crosstalk = better)."""
    seeds = [s for s in records if all(c in records[s] for c in CONTROLLERS)]
    if not seeds:
        return ["(no seed with both controllers yet)"]
    rows = []
    for name, key in [("crosstalk", "crosstalk"), ("efficiency", "efficiency"), ("loc_fidelity", "loc_fidelity")]:
        change = [records[s]["heuristic"]["final"][key] / records[s]["plain"]["final"][key] - 1 for s in seeds]
        rows.append([name, str(len(seeds)), f"{np.median(change):+.1%}", f"{min(change):+.1%}", f"{max(change):+.1%}"])
    return table(["heuristic vs plain", "seeds", "median_change", "min", "max"], rows)


def trace_lines(records: dict) -> list[str]:
    """Padded crosstalk (%) after every chunk, one column per seed and controller."""
    columns = [(s, c) for s in records for c in CONTROLLERS if c in records[s]]
    iterations = records[columns[0][0]][columns[0][1]]["trace"]["iteration"]
    headers = ["iteration"] + [f"{c}_s{s}" for s, c in columns]
    rows = [[str(it)] + [pct(records[s][c]["trace"]["crosstalk"][i]) for s, c in columns] for i, it in enumerate(iterations)]
    return table(headers, rows)


def write_log(path: Path, run_info: dict, system: SystemConfig, env_cfg: EnvConfig, records: dict, files: list[str]) -> None:
    lines = ["GA VS HEURISTIC LOG", ""]
    lines += ["[run]"] + key_values(run_info) + [""]
    lines += ["[definitions]"] + DEFINITIONS + [""]
    lines += ["[system]"] + key_values(asdict(system)) + [""]
    env_info = asdict(env_cfg)
    lines += ["[ga_config]"] + key_values(env_info.pop("ga")) + [""]
    lines += ["[env_config]"] + key_values(env_info) + [""]
    lines += ["[heuristic_config]"] + key_values(asdict(HeuristicConfig())) + [""]
    rows = []
    for seed, by_controller in records.items():
        plain_final = by_controller["plain"]["final"]["crosstalk"] if "plain" in by_controller else None
        rows += [result_row(seed, by_controller[c], plain_final) for c in CONTROLLERS if c in by_controller]
    lines += ["[results]"] + table(RESULT_COLUMNS, rows) + [""]
    if records:
        lines += ["[summary]"] + summary_lines(records) + [""]
        lines += ["[trace]"] + trace_lines(records) + [""]
    lines += ["[files]"] + files
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figure(records: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c, colour in zip(CONTROLLERS, ["tab:red", "tab:blue"]):
        for i, by_controller in enumerate(records.values()):
            if c in by_controller:
                t = by_controller[c]["trace"]
                ax.plot(t["iteration"][1:], [100 * x for x in t["crosstalk"][1:]], color=colour, alpha=0.6,
                        label=c if i == 0 else None)
    ax.set(title="Padded crosstalk during design", xlabel="GA iteration", ylabel="average crosstalk (%)", yscale="log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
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
    env_cfg = EnvConfig(chunk_iterations=args.chunk, max_iterations=args.iterations)
    env = MPLCEnv(MPLC(system, device, dtype), env_cfg)
    total = len(args.seeds) * len(CONTROLLERS)
    run_info = {
        "started": now(),
        "finished": "",
        "episodes_completed": f"0 / {total}",
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "host": platform.node(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "dtype": str(dtype).replace("torch.", ""),
        "N": args.n_modes,
        "M": args.planes,
        "seeds": " ".join(map(str, args.seeds)),
    }

    base_task = load_speckle_sorter(args.data, args.n_modes, args.n_px, device, dtype)
    records: dict[int, dict[str, dict]] = {}

    def log() -> None:
        files = sorted(p.name for p in folder.iterdir() if p != log_path)
        write_log(log_path, run_info, system, env_cfg, records, files)

    log()
    try:
        for seed in args.seeds:
            task = make_instance(base_task, seed)
            records[seed] = {}
            for controller in CONTROLLERS:
                record = run_episode(env, task, controller)
                torch.save({"seed": seed, **record}, folder / f"{controller}_seed{seed}.pt")
                records[seed][controller] = record
                run_info["episodes_completed"] = f"{sum(len(r) for r in records.values())} / {total}"
                log()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        make_figure(records, folder / "crosstalk_traces.png")
    finally:
        run_info["finished"] = now()
        log()


if __name__ == "__main__":
    main()
