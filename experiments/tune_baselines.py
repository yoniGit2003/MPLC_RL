"""The baselines RL must beat besides the authors' GA, each tuned fairly, then run on the RL runs' test problems:

  tuned GA   the authors' GA with a fixed schedule for its knobs (rl/env.py GASchedule): the step size falls
             smoothly to x step_end at the end of the budget, beta and gamma constant. The plan compares
             RL against tuned GA, and if RL's gain were only "a smaller step late in the run", a fixed
             schedule would match it.
  vanilla GD gradient descent with Adam on all masks at once, same objective and budget (mplc/gradient_descent.py);
             its learning rate is tuned the same way.

Phases (a stopped run continues with --resume; finished designs are reused):
  1. tuning, on development problems only (seeds 1-10, default 1 2; never on validation or test problems):
       plain GA (the reference for the margins), then GA schedules one knob at a time:
         a. step_end in STEP_ENDS (beta 2, gamma 0)
         b. with the best step_end: beta in BETAS (gamma 0), then gamma in GAMMAS (beta 2)
       then GD with each learning rate in LEARNING_RATES.
       Best = highest mean score over plain GA (--select score: at least as good on every metric, the
       research question) or lowest mean final crosstalk (--select crosstalk, the fair match for job 1355).
  2. test: the best schedule ("tuned-ga") and the best GD ("gd") on the test problems (default 0, 200-209,
     the same as train_rl_controller.py), with masks, for experiments/compare_methods.py.

All designs: padded metrics at the same design costs as the RL runs, and plain GA's budget (1500 iterations).

Everything goes into one folder, outputs/tune_baselines_<date_time>[_job<id>]/:
  run.log                      every number: the tuning table, the choice, the test results
  state.pt                     the run's settings (for --resume)
  dev_<config>_seed<k>.pt      trace and final metrics of each tuning design
  test_<method>_seed<k>.pt     each test design (method tuned-ga or gd), with its masks
  tuning.png                   every tried configuration: score over plain GA and final crosstalk

Examples (from the project root):
    python -m experiments.tune_baselines
    python -m experiments.tune_baselines --resume outputs/<run> --select crosstalk     # choose again, test the new choice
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
from rl.ga_comparison import METRICS, GACurve, margins, score

RUN_NAME = "tune_baselines"
STEP_ENDS = [0.7, 0.5, 0.35, 0.25]      # job 1355's controller ended its designs at ~0.4x the authors' step
BETAS = [1.5, 3.0]                      # the authors' 2
GAMMAS = [-0.5, -0.2]                   # the authors' 0; negative = penalise light outside all channels
LEARNING_RATES = [0.01, 0.03, 0.1]      # Adam, radians per step
PLAIN = GASchedule()
DEFAULT_TEST_SEEDS = [0] + list(range(200, 210))

TUNING_COLUMNS = ["config", "kind", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct",
                  *[f"margin_{m}" for m in METRICS], "score", "chosen"]
TEST_COLUMNS = ["seed", "method", "config", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "propagations"]
DEFINITIONS = [
    "tuning rows: means over the development problems; margins over plain GA on the same problem (log-ratio, > 0 better)",
    "score: the smallest of the four margins; >= 0 means at least as good as plain GA on every metric",
    "ga_s<step_end>_b<beta>_g<gamma>: GA, step size falling to x step_end at the end of the budget; gd_lr<rate>: vanilla GD",
    "all crosstalk/efficiency numbers padded, in %",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_PATH)
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    p.add_argument("--resume", type=Path, default=None, help="run folder to continue; its settings are reused")
    p.add_argument("--select", choices=["score", "crosstalk"], default="score")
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


class Tuning:
    """Plays (or reloads) the development designs of each configuration and scores them against plain GA."""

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

    def summary(self, key: str) -> dict:
        """Means over the development problems: final metrics, and margins over plain GA on the same problem."""
        records, plain = self.results[key]["records"], self.results[ga_key(PLAIN)]["records"]
        per_problem = [margins(r["trace"], GACurve.from_trace(p["trace"])) for r, p in zip(records, plain)]
        out = {k: float(np.mean([r["final"][k] for r in records])) for k in ("crosstalk", "efficiency", "worst_crosstalk")}
        out.update({f"margin_{m}": float(np.mean([p[m] for p in per_problem])) for m in METRICS})
        out["score"] = float(np.mean([score(p) for p in per_problem]))
        return out

    def best(self, kind: str, select: str) -> str:
        keys = [k for k, v in self.results.items() if v["kind"] == kind]
        if select == "score":
            return max(keys, key=lambda k: self.summary(k)["score"])
        return min(keys, key=lambda k: self.summary(k)["crosstalk"])


def write_log(path: Path, run_info: dict, args: dict, tuning: Tuning, chosen: dict, test: dict, files: list[str]) -> None:
    lines = ["TUNED BASELINES LOG", ""]
    lines += ["[run]"] + key_values(run_info) + [""]
    lines += ["[definitions]"] + DEFINITIONS + [""]
    lines += ["[settings]"] + key_values({k: (" ".join(map(str, v)) if isinstance(v, list) else v) for k, v in args.items()}) + [""]
    rows = []
    if ga_key(PLAIN) in tuning.results:
        for key, v in tuning.results.items():
            s = tuning.summary(key)
            rows.append([key, v["kind"], pct(s["crosstalk"]), pct(s["efficiency"]), pct(s["worst_crosstalk"])]
                        + [f"{s[f'margin_{m}']:+.4f}" for m in METRICS] + [f"{s['score']:+.4f}",
                                                                          "<-" if key in chosen.values() else ""])
    lines += [f"[tuning]  on development problems {' '.join(map(str, args['dev_seeds']))}, chosen by {args['select']}"]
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
    summaries = [tuning.summary(k) for k in keys]
    colours = ["tab:red" if k == ga_key(PLAIN) else "tab:purple" if tuning.results[k]["kind"] == "gd" else "tab:orange" for k in keys]
    fig, ax = plt.subplots(1, 2, figsize=(15, 0.35 * len(keys) + 2))
    y = np.arange(len(keys))
    for a, (field, title) in zip(ax, [("score", "Score over plain GA (smallest margin; > 0 = better on all four)"),
                                      ("crosstalk", "Final padded crosstalk (%)")]):
        values = [s[field] * (100 if field == "crosstalk" else 1) for s in summaries]
        a.barh(y, values, color=colours)
        a.set(title=title, yticks=y, yticklabels=[k + ("  <- chosen" if k in chosen.values() else "") for k in keys])
        a.invert_yaxis()
        a.grid(alpha=0.3, axis="x")
    ax[0].axvline(0, color="grey", lw=1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    cli = parse_args()
    if cli.resume:
        folder = cli.resume
        args = {**torch.load(folder / "state.pt", weights_only=True)["args"], "device": cli.device, "select": cli.select}
    else:
        folder = run_folder(cli.out_root, RUN_NAME)
        args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cli).items() if k != "resume"}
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
        log("tuning: plain GA and the step-size schedules")
        for schedule in [PLAIN] + [GASchedule(step_end=s) for s in STEP_ENDS]:
            tuning.run(ga_key(schedule), "ga", schedule)
            log("tuning: step-size schedules")
        step_end = tuning.results[tuning.best("ga", args["select"])]["config"].step_end
        for schedule in [GASchedule(step_end=step_end, beta=b) for b in BETAS] + [GASchedule(step_end=step_end, gamma=g) for g in GAMMAS]:
            tuning.run(ga_key(schedule), "ga", schedule)
            log("tuning: beta and gamma")
        for rate in LEARNING_RATES:
            tuning.run(gd_key(GDConfig(learning_rate=rate)), "gd", GDConfig(learning_rate=rate))
            log("tuning: vanilla GD")
        chosen = {"tuned-ga": tuning.best("ga", args["select"]), "gd": tuning.best("gd", args["select"])}
        plot_tuning(tuning, chosen, folder / "tuning.png")

        # 2. test: the chosen configurations on the test problems (redone if the choice changed)
        for seed in args["test_seeds"]:
            test[seed] = {}
            for method, key in chosen.items():
                path = folder / f"test_{method}_seed{seed}.pt"
                record = torch.load(path, weights_only=True) if path.exists() else None
                if record is None or record["config_key"] != key:
                    log(f"test: {method} on problem {seed}")
                    v = tuning.results[key]
                    job = design_job("schedule" if v["kind"] == "ga" else "gd", seed, keep="masks",
                                     schedule=v["config"] if v["kind"] == "ga" else None,
                                     gd=v["config"] if v["kind"] == "gd" else None)
                    record = {**player.play([job])[0], "config_key": key}
                    record.pop("steps", None)
                    torch.save(record, path)
                test[seed][method] = record
    finally:
        run_info["finished"] = now()
        log("finished" if all(len(test.get(s, {})) == 2 for s in args["test_seeds"]) else "stopped")


if __name__ == "__main__":
    main()
