"""The opponents RL must beat besides plain GA and WFM, at one size, on the RL runs' test problems:

  tuned GA   the authors' GA with a fixed schedule (rl/env.py GASchedule): the step size falls smoothly to
             x step_end by the end of the budget. Its dial, beta (how hard crosstalk is punished), trades
             crosstalk against efficiency, so tuned GA is run at several dial settings: each is one dot of
             the opponents' line in experiments/compare_methods.py.
  vanilla GD gradient descent with Adam on all masks at once, same objective and budget (mplc/gradient_descent.py).

Phases (a stopped run continues with --resume; finished designs are reused):
  1. tuning, on development problems only (default 1 2; never on validation or test problems):
       GA with each step_end in STEP_ENDS (and plain GA, step_end 1): the lowest mean final crosstalk wins;
       GD with each learning rate in LEARNING_RATES: the lowest mean final crosstalk wins.
  2. test, on the test problems (default 0, 200-209, the same as train_rl_controller.py), with masks:
       the chosen schedule at every beta in --betas (default 1 2 4 8; the authors use 2), and the chosen GD.
     More dial settings later (e.g. when an RL design has more light than every opponent):
       python -m experiments.tune_baselines --resume outputs/<run> --betas 0.5

All designs: padded metrics at the same design costs as the RL runs, and plain GA's budget (1500 iterations).

Everything goes into one folder, outputs/tune_baselines_<date_time>[_job<id>]/:
  run.log                         every number: the tuning table, the choices, the test results
  state.pt                        the run's settings (for --resume)
  dev_<config>_seed<k>.pt         trace and final metrics of each tuning design
  test_tuned-ga-b<beta>_seed<k>.pt, test_gd_seed<k>.pt    each test design, with its masks
  tuning.png                      every tried configuration: final crosstalk and efficiency on the development problems

Examples (from the project root):
    python -m experiments.tune_baselines                       # 55 modes, 5 masks
    python -m experiments.tune_baselines --n-modes 78 --planes 5
"""
from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mplc.gradient_descent import GDConfig
from mplc.run_log import git_commit, key_values, now, pct, run_folder, table
from mplc.sorter import DATA_PATH
from rl.designs import DesignPlayer, design_job
from rl.env import GASchedule

RUN_NAME = "tune_baselines"
STEP_ENDS = [1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1]   # 1.0 = the authors' constant step. Job 1355's controller
# ended its designs at 0.21x the authors' step, so a fixed schedule must be allowed at least that low to be a
# fair competitor: the grid brackets it on both sides.
LEARNING_RATES = [0.01, 0.03, 0.1]        # Adam, radians per step
DIAL_BETAS = [1.0, 2.0, 4.0, 8.0]         # the authors' 2; smaller = more light, more crosstalk
DEFAULT_TEST_SEEDS = [0] + list(range(200, 210))

TUNING_COLUMNS = ["config", "kind", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "chosen"]
TEST_COLUMNS = ["seed", "method", "config", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "propagations"]
DEFINITIONS = [
    "tuning rows: means over the development problems; the lowest crosstalk is chosen, for GA and for GD",
    "ga_s<step_end>_b<beta>_g<gamma>: GA, step size falling to x step_end at the end of the budget; gd_lr<rate>: vanilla GD",
    "test methods: tuned-ga-b<beta> = the chosen schedule at that dial setting (one dot of the opponents' line); gd = the chosen GD",
    "all crosstalk/efficiency numbers padded, in %",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_PATH)
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    p.add_argument("--resume", type=Path, default=None, help="run folder to continue; its settings are reused")
    p.add_argument("--betas", type=float, nargs="+", default=None,
                   help=f"dial settings on the test problems (default {' '.join(f'{b:g}' for b in DIAL_BETAS)}; "
                        "with --resume they are added to the run's)")
    p.add_argument("--n-modes", type=int, default=55)
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--n-px", type=int, default=700)
    p.add_argument("--iterations", type=int, default=1500, help="the budget is plain GA's cost for this many")
    p.add_argument("--chunk", type=int, default=25, help="GA iterations between measurements, as in the RL runs")
    p.add_argument("--dev-seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--test-seeds", type=int, nargs="+", default=DEFAULT_TEST_SEEDS)
    p.add_argument("--single", action="store_true", help="complex64 instead of complex128 (halves memory)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def ga_key(s: GASchedule) -> str:
    return f"ga_s{s.step_end:g}_b{s.beta:g}_g{s.gamma:g}"


def gd_key(c: GDConfig) -> str:
    return f"gd_lr{c.learning_rate:g}"


def dial_method(beta: float) -> str:
    return f"tuned-ga-b{beta:g}"


class Tuning:
    """Plays (or reloads) the development designs of each configuration."""

    def __init__(self, folder: Path, player: DesignPlayer, seeds: list[int]):
        self.folder, self.player, self.seeds = folder, player, seeds
        self.results: dict[str, dict] = {}     # key -> {"kind", "config", "records"}

    def run(self, key: str, kind: str, config) -> None:
        records = []
        for seed in self.seeds:
            path = self.folder / f"dev_{key}_seed{seed}.pt"
            if not path.exists():
                job = design_job("schedule" if kind == "ga" else "gd", seed,
                                 schedule=config if kind == "ga" else None, gd=config if kind == "gd" else None)
                torch.save(self.player.play([job])[0], path)
            records.append(torch.load(path, weights_only=True))
        self.results[key] = {"kind": kind, "config": config, "records": records}

    def mean(self, key: str, metric: str) -> float:
        return float(np.mean([r["final"][metric] for r in self.results[key]["records"]]))

    def best(self, kind: str) -> str:
        """The configuration of this kind with the lowest mean final crosstalk on the development problems."""
        return min((k for k, v in self.results.items() if v["kind"] == kind), key=lambda k: self.mean(k, "crosstalk"))


def write_log(path: Path, run_info: dict, args: dict, tuning: Tuning, chosen: dict, test: dict, files: list[str]) -> None:
    lines = ["TUNED BASELINES LOG", ""]
    lines += ["[run]"] + key_values(run_info) + [""]
    lines += ["[definitions]"] + DEFINITIONS + [""]
    lines += ["[settings]"] + key_values({k: (" ".join(map(str, v)) if isinstance(v, list) else v) for k, v in args.items()}) + [""]
    rows = [[key, v["kind"], pct(tuning.mean(key, "crosstalk")), pct(tuning.mean(key, "efficiency")),
             pct(tuning.mean(key, "worst_crosstalk")), "<-" if key in chosen.values() else ""]
            for key, v in tuning.results.items()]
    lines += [f"[tuning]  on development problems {' '.join(map(str, args['dev_seeds']))}, chosen by the lowest crosstalk"]
    lines += table(TUNING_COLUMNS, rows) + [""]
    rows = [[str(seed), method, r["config_key"], pct(r["final"]["crosstalk"]), pct(r["final"]["efficiency"]),
             pct(r["final"]["worst_crosstalk"]), str(r["propagations"])]
            for seed, by_method in test.items() for method, r in by_method.items()]
    lines += ["[test]  compare with plain GA, WFM and RL: python -m experiments.compare_methods <rl runs> <this folder>"]
    lines += table(TEST_COLUMNS, rows) + [""]
    lines += ["[files]"] + files
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_tuning(tuning: Tuning, chosen: dict, path: Path) -> None:
    keys = list(tuning.results)
    colours = ["tab:purple" if tuning.results[k]["kind"] == "gd" else "tab:red" if k == ga_key(GASchedule()) else "tab:orange"
               for k in keys]
    fig, ax = plt.subplots(1, 2, figsize=(14, 0.35 * len(keys) + 2))
    y = np.arange(len(keys))
    for a, (metric, title) in zip(ax, [("crosstalk", "Final padded crosstalk (%), mean over the development problems"),
                                       ("efficiency", "Final padded efficiency (%), mean over the development problems")]):
        a.barh(y, [100 * tuning.mean(k, metric) for k in keys], color=colours)
        a.set(title=title, yticks=y, yticklabels=[k + ("  <- chosen" if k in chosen.values() else "") for k in keys])
        a.invert_yaxis()
        a.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cli = parse_args()
    if cli.resume:
        folder = cli.resume
        args = {**torch.load(folder / "state.pt", weights_only=True)["args"], "device": cli.device}
        args.pop("select", None)   # runs from before the dial settings chose one configuration
        args["betas"] = sorted(set(args.get("betas", DIAL_BETAS)) | set(cli.betas or []))
    else:
        folder = run_folder(cli.out_root, RUN_NAME)
        args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cli).items() if k != "resume"}
        args["betas"] = sorted(cli.betas or DIAL_BETAS)
    torch.save({"args": args}, folder / "state.pt")
    log_path = folder / "run.log"
    setup = {**args, "reward": "crosstalk"}   # the reward does not matter here: no controller
    player = DesignPlayer(setup, torch.device(args["device"]))
    run_info = {"started": now(), "finished": "", "phase": "", "git_commit": git_commit(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "host": platform.node(), "device": player.device_name,
                "torch": torch.__version__, "N": args["n_modes"], "M": args["planes"]}
    tuning, chosen, test = Tuning(folder, player, args["dev_seeds"]), {}, {}

    def log(phase: str) -> None:
        run_info["phase"] = phase
        files = sorted(p.name for p in folder.iterdir() if p != log_path)
        write_log(log_path, run_info, args, tuning, chosen, test, files)

    try:
        # 1. tuning on the development problems
        for step_end in STEP_ENDS:
            log("tuning: step-size schedules")
            schedule = GASchedule(step_end=step_end)
            tuning.run(ga_key(schedule), "ga", schedule)
        for rate in LEARNING_RATES:
            log("tuning: vanilla GD")
            tuning.run(gd_key(GDConfig(learning_rate=rate)), "gd", GDConfig(learning_rate=rate))
        chosen = {"ga": tuning.best("ga"), "gd": tuning.best("gd")}
        plot_tuning(tuning, chosen, folder / "tuning.png")

        # 2. test: the chosen schedule at every dial setting, and the chosen GD (redone if the choice changed)
        step_end = tuning.results[chosen["ga"]]["config"].step_end
        configs = {dial_method(b): ("schedule", GASchedule(step_end=step_end, beta=b)) for b in args["betas"]}
        configs["gd"] = ("gd", tuning.results[chosen["gd"]]["config"])
        for seed in args["test_seeds"]:
            test[seed] = {}
            for method, (kind, config) in configs.items():
                key = ga_key(config) if kind == "schedule" else gd_key(config)
                path = folder / f"test_{method}_seed{seed}.pt"
                record = torch.load(path, weights_only=True) if path.exists() else None
                if record is None or record["config_key"] != key:
                    log(f"test: {method} on problem {seed}")
                    job = design_job(kind, seed, keep="masks", schedule=config if kind == "schedule" else None,
                                     gd=config if kind == "gd" else None)
                    record = {**player.play([job])[0], "config_key": key}
                    record.pop("steps", None)
                    torch.save(record, path)
                test[seed][method] = record
    finally:
        run_info["finished"] = now()
        log("finished" if all(len(test.get(s, {})) == len(args["betas"]) + 1 for s in args["test_seeds"]) else "stopped")


if __name__ == "__main__":
    main()
