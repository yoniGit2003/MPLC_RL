"""The other design methods at one problem size, on the same test problems as the RL runs.

  vanilla GD   gradient descent with Adam on all masks at once, same objective and budget
               (mplc/gradient_descent.py). One of "the methods in use"; run at every size we compare.
  ablation     a trained controller's own recorded knob path, replayed with only some knobs switched
               on (rl/env.py RecordedSchedule). This asks which part of what the controller learned did
               the work: the step-size shape, the beta ramp, or the two together.
  tuned GA     (--tune-beta) the authors' GA with beta chosen on the development problems. Beta is how
               hard the objective punishes light in the wrong channel; the authors use 2. This is the
               simplest tuning anyone would do, and it matters a lot: at a constant beta 5 the crosstalk
               is below what job 1355's controller reached (whose own beta was capped at 5 too).
               Until 2026-12-03 the environment also cut a schedule's beta at 5, so the designs then
               called beta 8, 16 and 32 were all beta 5; they were renamed ga_b5 / tuned-ga-b5.
               The sweep without that cap (job 1819) found no best beta: more beta means less crosstalk
               and less light, all the way up. So tuned GA is a curve, crosstalk against efficiency, and
               --curve-betas runs chosen points of it on the test problems (test_tuned-ga-b<beta>_*).
               (A fixed step-size *schedule* is not tuned any more: the best of seven decays gained
               0.01 dB where the controller gains 0.73 dB, so that family is settled.)

Phases. Everything is skipped if its file is already in the folder, so running this again continues it:
  1. tuning     on development problems only (default 1 2; never on validation or test problems):
                vanilla GD at each learning rate in LEARNING_RATES, and with --tune-beta GA at each beta in
                BETAS. Lowest mean final crosstalk wins, per kind.
  2. test       on the test problems (default 0 and 200-209), each with its masks: the chosen GD, the
                winning beta (--tune-beta), the --curve-betas points, and the ablation variants (--schedules).

All designs: padded metrics at the same design costs as the RL runs, and plain GA's budget.

One folder per problem size, outputs/baselines/<N>modes_<M>masks/, so everything ever compared at that
size sits together (job 1748's designs are in outputs/baselines/55modes_5masks/ for exactly this reason):
  run.log                          every number: the tuning table, the choice, the test results
  settings.pt                      the size and budget these designs were made with
  dev_<config>_seed<k>.pt          trace and final metrics of each tuning design
  test_gd_seed<k>.pt               vanilla GD on a test problem, with its masks
  test_schedule-<knobs>_seed<k>.pt one ablation variant on a test problem, with its masks
  test_tuned-ga-b<beta>_seed<k>.pt tuned GA at a constant beta: the sweep's winner, and the --curve-betas points
  tuning.png                       every tried configuration on the development problems

Examples (from the project root):
    python -m experiments.baselines --schedules schedules_job1355.json      # 55 modes, 5 masks: GD + the ablation
    python -m experiments.baselines --n-modes 70 --planes 5                 # vanilla GD at another size
"""
from __future__ import annotations

import argparse
import json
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
from rl.env import GASchedule, RecordedSchedule
from rl.ga_comparison import LightCurve

RUN_NAME = "baselines"
LEARNING_RATES = [0.01, 0.03, 0.1, 0.3]   # Adam, radians per step; 0.1 was the best of the first three
# --tune-beta. The authors use 2. 1.25-1.75 (2026-12-06) and 0.5, 0.75 (2026-12-07) were added where job 1824's
# controller landed, so its margin below the curve rests on measured points, not on the curve's extension.
BETAS = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 4.0, 5.0, 8.0, 16.0, 32.0, 64.0]
# Which knobs each ablation variant replays. "all" is the controller's whole path, so it shows how much
# of the controller is the schedule alone; the others say which knob carried it.
ABLATIONS = {"schedule-step": ("step",), "schedule-beta": ("beta",),
             "schedule-beta-gamma": ("beta", "gamma"), "schedule-interventions": ("interventions",),
             "schedule-beta-interventions": ("beta", "interventions"),
             "schedule-all": ("step", "beta", "gamma", "interventions")}
DEFAULT_TEST_SEEDS = [0] + list(range(200, 210))

TUNING_COLUMNS = ["config", "kind", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "chosen"]
TEST_COLUMNS = ["seed", "method", "config", "crosstalk_pct", "crosstalk_db", "efficiency_pct",
                "worst_crosstalk_pct", "propagations"]
DEFINITIONS = [
    "tuning rows: means over the development problems; the lowest crosstalk wins, per kind",
    "gd_lr<rate>: vanilla GD; ga_b<beta>: GA at that beta, the authors' settings otherwise",
    "schedule-<knobs>: the controller's recorded path for that problem, replaying only those knobs; "
    "a knob that is off stays at the authors' value all design long",
    "all crosstalk/efficiency numbers padded, in %; crosstalk_db = 10 log10 of the fraction",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_PATH)
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    p.add_argument("--schedules", type=Path, default=None,
                   help="a controller's recorded paths (schedules_job1355.json): runs the ablation variants")
    p.add_argument("--tune-beta", action="store_true",
                   help=f"also choose GA's beta over {BETAS} on the development problems, then test it")
    p.add_argument("--curve-betas", type=float, nargs="+", default=[],
                   help="also run GA at each of these constant betas on the test problems: points of tuned GA's "
                        "crosstalk-against-light curve. Nothing is chosen among them, so no setting is picked on "
                        "the test problems; the whole curve is the rival")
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
    return f"ga_b{s.beta:g}"


def sweep_designs(folder: Path) -> dict[float, list[dict]]:
    """The final metrics of the beta sweep kept in `folder` (dev_ga_b<beta>_seed<k>.pt), {beta: [final, ...]}."""
    finals: dict[float, list[dict]] = {}
    for path in sorted(Path(folder).glob("dev_ga_b*_seed*.pt")):
        beta = float(path.stem.removeprefix("dev_ga_b").split("_seed")[0])
        finals.setdefault(beta, []).append(torch.load(path, weights_only=True)["final"])
    if len(finals) < 2 or len({len(v) for v in finals.values()}) != 1:
        raise SystemExit(f"{folder} holds no finished beta sweep (run baselines.py --tune-beta at this size first)")
    return finals


def tuned_beta(folder: Path) -> float:
    """The beta that won the sweep kept in `folder`: the lowest mean final crosstalk over its development
    designs, i.e. the same choice --tune-beta makes (train_rl_controller.py --beta-start tuned)."""
    finals = sweep_designs(folder)
    return min(finals, key=lambda beta: float(np.mean([f["crosstalk"] for f in finals[beta]])))


def light_curve(folder: Path) -> LightCurve:
    """Tuned GA's crosstalk-against-light curve from the sweep's development designs: what the
    "below_curve" reward measures against (train_rl_controller.py --reward below_curve)."""
    return LightCurve.from_designs(sweep_designs(folder))


def gd_key(c: GDConfig) -> str:
    return f"gd_lr{c.learning_rate:g}"


def db(fraction: float) -> str:
    return f"{10 * np.log10(max(fraction, 1e-12)):.2f}"


def load_schedules(path: Path, n_modes: int, planes: int) -> dict[int, dict]:
    """The recorded knob paths, keyed by test problem; refuses paths recorded at another size.

    `path` is either a training run's folder (its test_rl_*.pt designs are read) or the small JSON
    those were written to, which is what the cluster gets: schedules_job1355.json was made from
    outputs/rl_crosstalk_55modes_5masks this way.
    """
    path = Path(path)
    if path.is_dir():
        doc = {"n_modes": n_modes, "planes": planes, "paths": {}}
        for design in sorted(path.glob("test_rl_seed*.pt")):
            seed = design.stem.split("seed")[1]
            settings = torch.load(design, weights_only=True)["settings"]
            doc["paths"][seed] = {k: list(settings[k]) for k in ("step_scale", "beta", "gamma", "perturbation", "budget_used")}
        if not doc["paths"]:
            raise SystemExit(f"{path} holds no test_rl_*.pt designs to read a controller's path from")
        return {int(seed): values for seed, values in doc["paths"].items()}
    doc = json.loads(path.read_text())
    if (doc["n_modes"], doc["planes"]) != (n_modes, planes):
        raise SystemExit(f"{path} holds paths for {doc['n_modes']} modes and {doc['planes']} masks, "
                         f"not {n_modes} and {planes}: a controller's path only replays at its own size")
    return {int(seed): values for seed, values in doc["paths"].items()}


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
    lines = ["BASELINES LOG", ""]
    lines += ["[run]"] + key_values(run_info) + [""]
    lines += ["[definitions]"] + DEFINITIONS + [""]
    lines += ["[settings]"] + key_values({k: (" ".join(map(str, v)) if isinstance(v, list) else v)
                                          for k, v in args.items()}) + [""]
    rows = [[key, v["kind"], pct(tuning.mean(key, "crosstalk")), pct(tuning.mean(key, "efficiency")),
             pct(tuning.mean(key, "worst_crosstalk")), "<-" if key in chosen.values() else ""]
            for key, v in tuning.results.items()]
    lines += [f"[tuning]  on development problems {' '.join(map(str, args['dev_seeds']))}, lowest crosstalk wins"]
    lines += table(TUNING_COLUMNS, rows) + [""]
    rows = [[str(seed), method, r.get("config_key", ""), pct(r["final"]["crosstalk"]), db(r["final"]["crosstalk"]),
             pct(r["final"]["efficiency"]), pct(r["final"]["worst_crosstalk"]), str(r["propagations"])]
            for seed, by_method in test.items() for method, r in by_method.items()]
    lines += ["[test]  compare with plain GA, WFM and the RL runs: "
              "python -m experiments.compare_methods <rl run> <this folder>"]
    lines += table(TEST_COLUMNS, rows) + [""]
    lines += ["[files]"] + files
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_tuning(tuning: Tuning, chosen: dict, path: Path) -> None:
    keys = list(tuning.results)
    if not keys:
        return
    colours = ["tab:purple" if tuning.results[k]["kind"] == "gd" else "tab:orange" for k in keys]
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
    args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cli).items()}
    folder = run_folder(cli.out_root, f"{RUN_NAME}/{cli.n_modes}modes_{cli.planes}masks")
    torch.save({"args": args}, folder / "settings.pt")   # the size and budget, for compare_methods
    log_path = folder / "run.log"
    setup = {**args, "reward": "crosstalk"}   # the reward does not matter here: no controller is trained
    player = DesignPlayer(setup, torch.device(args["device"]))
    schedules = load_schedules(Path(args["schedules"]), args["n_modes"], args["planes"]) if args.get("schedules") else {}
    run_info = {"started": now(), "finished": "", "phase": "", "git_commit": git_commit(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "host": platform.node(),
                "device": player.device_name, "torch": torch.__version__, "N": args["n_modes"], "M": args["planes"],
                "ablation_variants": " ".join(ABLATIONS) if schedules else "(none: no --schedules)"}
    tuning, chosen, test = Tuning(folder, player, args["dev_seeds"]), {}, {}
    jobs: dict[str, tuple] = {}

    def log(phase: str) -> None:
        run_info["phase"] = phase
        files = sorted(p.name for p in folder.iterdir() if p != log_path)
        write_log(log_path, run_info, args, tuning, chosen, test, files)

    try:
        # 1. tuning on the development problems
        for rate in LEARNING_RATES:
            log("tuning: vanilla GD")
            tuning.run(gd_key(GDConfig(learning_rate=rate)), "gd", GDConfig(learning_rate=rate))
        chosen = {"gd": tuning.best("gd")}
        if args["tune_beta"]:
            for beta in BETAS:
                log(f"tuning: GA at beta {beta:g}")
                tuning.run(ga_key(GASchedule(beta=beta)), "ga", GASchedule(beta=beta))
            chosen["ga"] = tuning.best("ga")
        plot_tuning(tuning, chosen, folder / "tuning.png")

        # 2. the test problems: the chosen GD, every ablation variant, and (optionally) tuned GA's dials
        jobs = {"gd": ("gd", tuning.results[chosen["gd"]]["config"])}
        if args["tune_beta"]:
            best = tuning.results[chosen["ga"]]["config"]
            jobs[f"tuned-ga-b{best.beta:g}"] = ("schedule", best)
        for beta in args["curve_betas"]:
            jobs.setdefault(f"tuned-ga-b{beta:g}", ("schedule", GASchedule(beta=beta)))
        for seed in args["test_seeds"]:
            test[seed] = {}
            for method, (kind, config) in jobs.items():
                path = folder / f"test_{method}_seed{seed}.pt"
                key = gd_key(config) if kind == "gd" else ga_key(config)
                record = torch.load(path, weights_only=True) if path.exists() else None
                if record is None or record.get("config_key") != key:
                    log(f"test: {method} on problem {seed}")
                    job = design_job(kind, seed, keep="masks", gd=config if kind == "gd" else None,
                                     schedule=config if kind == "schedule" else None)
                    record = {**player.play([job])[0], "config_key": key}
                    record.pop("steps", None)
                    torch.save(record, path)
                test[seed][method] = record
            for method, knobs in ABLATIONS.items():
                if seed not in schedules:
                    continue
                path = folder / f"test_{method}_seed{seed}.pt"
                if path.exists():
                    record = torch.load(path, weights_only=True)
                else:
                    log(f"test: {method} on problem {seed}")
                    played = schedules[seed]
                    schedule = RecordedSchedule(tuple(played["step_scale"]), tuple(played["beta"]),
                                                tuple(played["gamma"]), knobs, tuple(played.get("perturbation", ())))
                    record = {**player.play([design_job("replay", seed, keep="masks", schedule=schedule)])[0],
                              "config_key": schedule.name}
                    record.pop("steps", None)
                    torch.save(record, path)
                test[seed][method] = record
    finally:
        run_info["finished"] = now()
        expected = len(jobs) + (len(ABLATIONS) if schedules else 0)
        log("finished" if expected and all(len(test.get(s, {})) == expected for s in args["test_seeds"]) else "stopped")


if __name__ == "__main__":
    main()
