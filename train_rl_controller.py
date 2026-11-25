"""Train the RL controller (PPO, rl/ppo.py) on the speckle sorter, 55 modes and 5 planes by default,
then test it against plain GA and WFM on problems it never saw.

Phases (a stopped run continues with --resume; finished work is not repeated):
  1. baseline   plain GA on the validation problems: the level to beat
  2. training   rounds of: play `episodes_per_round` episodes on new training problems with the
                current policy, then one PPO update. Every `validate_every` rounds the policy plays
                the validation problems deterministically; the best one is kept (policy_best.pt).
  3. test       the best policy, plain GA and WFM on the test problems. Problem 0 is the authors'
                original set, the same problem as the Stage A design (wfm_vs_ga_sorter, N=55, M=5),
                so its row can be read next to the earlier results; the others are new.
  4. figures

All designs get the same design cost: plain GA's for `iterations` iterations (45,005 propagations
at 5 planes); the controller's interventions are paid from it (see rl/env.py). WFM runs 1000
iterations as in Stage A, which costs less, but it has long stopped improving by then.

Problem seeds (make_instance), kept apart so that no decision is taken on test problems:
  1-10 development (Stage A), 100+ validation, 0 and 200+ test, 10000+ training.

Everything goes into one folder, outputs/train_rl_controller_<date_time>[_job<slurm id>]/:
  run.log                    every number (fixed structure, rewritten after every round and test design)
  checkpoint.pt              all that is needed to resume: networks, optimiser, observation scaling, history
  policy_best.pt             the trained controller: network weights + observation scaling + its round
  test_<method>_seed<k>.pt   per-chunk trace, chosen settings, final metrics and masks of each test design
  training_curves.png        return, final crosstalk (training and validation vs plain GA), interventions, PPO health
  test_comparison.png        final crosstalk, efficiency and worst mode per test problem: WFM, GA, RL
  test_traces.png            padded crosstalk against design cost, GA vs RL, every test problem
  policy_behaviour.png       what the controller does during a design: step size, beta, gamma, focus, interventions

Examples:
    python train_rl_controller.py
    python train_rl_controller.py --resume outputs/train_rl_controller_2026-11-26_1200_job1400 --rounds 100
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
from scipy.stats import wilcoxon

from mplc.algorithms import WFMConfig, run_wfm
from mplc.optics import MPLC, SystemConfig
from mplc.run_log import git_commit, key_values, now, pct, run_folder, table
from mplc.sorter import DATA_PATH, SorterTask, evaluate_padded, load_speckle_sorter, make_instance
from rl.env import OBSERVATION_NAMES, PERTURBATIONS, EnvConfig, MPLCEnv
from rl.ppo import ActorCritic, ObservationNorm, PPOConfig, play_episode, ppo_update, training_batch

RUN_NAME = "train_rl_controller"
TRAIN_SEED_START = 10_000
METHODS = ["wfm", "ga", "rl"]
INTERVENTIONS = PERTURBATIONS[1:]

TRAINING_COLUMNS = [
    "round", "episodes", "mean_return", "mean_final_crosstalk_pct", "kicks", "wfm_sweeps", "reverts", "focus_share",
    "final_step_scale", "entropy", "approx_kl", "clip_fraction", "explained_variance", "validation_crosstalk_pct", "minutes",
]
TEST_COLUMNS = [
    "seed", "method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "loc_fidelity_pct",
    "propagations", "propagations_to_ga_final", "kicks", "wfm_sweeps", "reverts",
]
DEFINITIONS = [
    "all crosstalk/efficiency/fidelity numbers are padded (no FFT wrap-around), in %, mode averages unless 'worst'",
    "return: sum of rewards over an episode = ln(starting crosstalk / final crosstalk)",
    "training columns are averages over the round's training episodes (sampled actions); kicks/wfm_sweeps/reverts per episode",
    "focus_share: fraction of decisions that used the focus mode weighting instead of the authors' rule",
    "final_step_scale: step size at the end of the episode, relative to the authors'",
    "entropy, approx_kl, clip_fraction, explained_variance: PPO health (see rl/ppo.py)",
    "validation_crosstalk_pct: mean final crosstalk of the deterministic policy on the validation problems",
    "propagations: design cost used; propagations_to_ga_final: cost at the first chunk end where the design was at or below plain GA's final crosstalk on the same problem",
    "wfm: 1000 iterations as in Stage A (its propagations are its own cost)",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_PATH, help="built automatically if missing")
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    p.add_argument("--resume", type=Path, default=None, help="run folder to continue; its settings are reused")
    p.add_argument("--n-modes", type=int, default=55)
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--n-px", type=int, default=700)
    p.add_argument("--iterations", type=int, default=1500, help="T_max: the budget is plain GA's cost for this many")
    p.add_argument("--chunk", type=int, default=25, help="K: GA iterations between decisions")
    p.add_argument("--rounds", type=int, default=60, help="total training rounds (can be raised when resuming)")
    p.add_argument("--episodes-per-round", type=int, default=8)
    p.add_argument("--validate-every", type=int, default=5)
    p.add_argument("--validation-seeds", type=int, nargs="+", default=[100, 101])
    p.add_argument("--test-seeds", type=int, nargs="+", default=[0] + list(range(200, 210)))
    p.add_argument("--seed", type=int, default=0, help="network initialisation and action sampling")
    p.add_argument("--single", action="store_true", help="complex64 instead of complex128 (halves memory)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ---------------------------------------------------------------- one design per method

def problem(base: SorterTask, seed: int) -> SorterTask:
    """Seed 0 is the authors' original set; other seeds mix it (make_instance)."""
    return base if seed == 0 else make_instance(base, seed)


def run_wfm_design(env: MPLCEnv, task: SorterTask) -> dict:
    mplc = env.mplc
    masks, history = run_wfm(mplc, task, WFMConfig(iterations=1000))
    with mplc.uncounted():
        final = evaluate_padded(mplc, masks, task)
    return {
        "final": {"crosstalk": final.crosstalk, "efficiency": final.efficiency, "loc_fidelity": final.loc_fidelity,
                  "worst_crosstalk": final.crosstalk_per_mode.max().item(),
                  "crosstalk_per_mode": final.crosstalk_per_mode, "efficiency_per_mode": final.efficiency_per_mode},
        "trace": {"propagations": history.propagations, "crosstalk": history.crosstalk},   # unpadded, every 10 iterations
        "interventions": {},
        "propagations": history.propagations_total,
        "masks": masks.float().cpu(),
    }


def strip(record: dict) -> dict:
    """A test record without what only training needs."""
    return {k: v for k, v in record.items() if k != "steps"}


def cost_to_reach(record: dict, crosstalk: float) -> int | None:
    for p, c in zip(record["trace"]["propagations"], record["trace"]["crosstalk"]):
        if c <= crosstalk:
            return p
    return None


# ---------------------------------------------------------------- log

def training_row(h: dict) -> list[str]:
    def f(key, fmt):
        return "" if h.get(key) is None else format(h[key], fmt)
    return [str(h["round"]), str(h["episodes"]), f("mean_return", ".4f"), pct(h["mean_final_crosstalk"]),
            f("kicks", ".2f"), f("wfm_sweeps", ".2f"), f("reverts", ".2f"), f("focus_share", ".3f"),
            f("final_step_scale", ".3f"), f("entropy", ".3f"), f("approx_kl", ".4f"), f("clip_fraction", ".3f"),
            f("explained_variance", ".3f"), "" if h["validation_crosstalk"] is None else pct(h["validation_crosstalk"]),
            f("minutes", ".1f")]


def test_rows(test: dict) -> list[list[str]]:
    rows = []
    for seed, by_method in test.items():
        ga_final = by_method["ga"]["final"]["crosstalk"] if "ga" in by_method else None
        for method in METHODS:
            if method not in by_method:
                continue
            r, f = by_method[method], by_method[method]["final"]
            reached = cost_to_reach(r, ga_final) if ga_final is not None and method != "wfm" else None
            n = r["interventions"]
            rows.append([str(seed), method, pct(f["crosstalk"]), pct(f["efficiency"]), pct(f["worst_crosstalk"]),
                         pct(f["loc_fidelity"]), str(r["propagations"]), "" if reached is None else str(reached),
                         str(n.get("kick", "")), str(n.get("wfm_sweep", "")), str(n.get("revert_to_best", ""))])
    return rows


def test_summary(test: dict) -> list[str]:
    """RL against plain GA on the same problems (paired), and against WFM."""
    seeds = [s for s in test if all(m in test[s] for m in METHODS)]
    if not seeds:
        return ["(no test problem finished for all methods yet)"]
    rows = []
    for name, key in [("crosstalk", "crosstalk"), ("efficiency", "efficiency"), ("worst_mode_crosstalk", "worst_crosstalk"),
                      ("loc_fidelity", "loc_fidelity")]:
        rl = np.array([test[s]["rl"]["final"][key] for s in seeds])
        ga = np.array([test[s]["ga"]["final"][key] for s in seeds])
        change = rl / ga - 1
        better = (change < 0) if "crosstalk" in key else (change > 0)
        p = wilcoxon(rl, ga).pvalue if len(seeds) > 1 and np.any(rl != ga) else float("nan")
        rows.append([name, str(len(seeds)), f"{np.median(change):+.1%}", f"{change.min():+.1%}", f"{change.max():+.1%}",
                     f"{better.sum()}/{len(seeds)}", f"{p:.3g}"])
    lines = table(["rl vs ga", "problems", "median_change", "min", "max", "rl_better", "wilcoxon_p"], rows)

    speed = [cost_to_reach(test[s]["rl"], test[s]["ga"]["final"]["crosstalk"]) for s in seeds]
    reached = [c / test[s]["ga"]["propagations"] for c, s in zip(speed, seeds) if c is not None]
    lines += ["", f"rl reached plain GA's final crosstalk on {len(reached)}/{len(seeds)} problems"
              + (f", using a median {np.median(reached):.0%} of plain GA's design cost" if reached else "")]
    wfm_ratio = [test[s]["rl"]["final"]["crosstalk"] / test[s]["wfm"]["final"]["crosstalk"] for s in seeds]
    lines += [f"rl crosstalk / wfm crosstalk: median {np.median(wfm_ratio):.3f}"]
    return lines


def write_log(path: Path, run_info: dict, args: dict, system: SystemConfig, env_cfg: EnvConfig, ppo_cfg: PPOConfig,
              state: dict, test: dict, files: list[str]) -> None:
    lines = ["RL CONTROLLER TRAINING LOG", ""]
    lines += ["[run]"] + key_values(run_info) + [""]
    lines += ["[definitions]"] + DEFINITIONS + [""]
    lines += ["[system]"] + key_values(asdict(system)) + [""]
    env_info = asdict(env_cfg)
    lines += ["[ga_config]"] + key_values(env_info.pop("ga")) + [""]
    lines += ["[env_config]"] + key_values(env_info) + [""]
    lines += ["[ppo_config]"] + key_values(asdict(ppo_cfg)) + [""]
    lines += ["[seeds]"] + key_values({"validation": " ".join(map(str, args["validation_seeds"])),
                                       "test": " ".join(map(str, args["test_seeds"])),
                                       "training": f"{TRAIN_SEED_START} to {TRAIN_SEED_START + state['train_episodes'] - 1}"}) + [""]
    baseline = state["validation_baseline"] or []
    lines += ["[validation_baseline]  plain GA on the validation problems"]
    lines += table(["seed", "crosstalk_pct"], [[str(s), pct(c)] for s, c in zip(args["validation_seeds"], baseline)]) + [""]
    lines += ["[training]"] + table(TRAINING_COLUMNS, [training_row(h) for h in state["history"]]) + [""]
    lines += ["[test_results]"] + table(TEST_COLUMNS, test_rows(test)) + [""]
    lines += ["[test_summary]"] + test_summary(test) + [""]
    lines += ["[files]"] + files
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- figures

def plot_training(state: dict, path: Path) -> None:
    h = state["history"]
    if not h:
        return
    rounds = [x["round"] for x in h]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(rounds, [x["mean_return"] for x in h], "o-", ms=3)
    ax[0, 0].set(title="Mean episode return  ln(start / final crosstalk)", xlabel="round")

    ax[0, 1].plot(rounds, [100 * x["mean_final_crosstalk"] for x in h], "o", ms=3, alpha=0.5, label="training (sampled actions)")
    val = [(x["round"], 100 * x["validation_crosstalk"]) for x in h if x["validation_crosstalk"] is not None]
    if val:
        ax[0, 1].plot(*zip(*val), "s-", label="validation (deterministic)")
    if state["validation_baseline"]:
        ax[0, 1].axhline(100 * np.mean(state["validation_baseline"]), color="tab:red", ls="--", label="plain GA (validation)")
    ax[0, 1].set(title="Final padded crosstalk", xlabel="round", ylabel="%")
    ax[0, 1].legend(fontsize=8)

    for key, label in [("kicks", "kicks"), ("wfm_sweeps", "WFM sweeps"), ("reverts", "reverts")]:
        ax[1, 0].plot(rounds, [x[key] for x in h], label=label)
    ax[1, 0].plot(rounds, [60 * x["focus_share"] for x in h], ls=":", label="decisions with focus")
    ax[1, 0].set(title="Interventions per episode", xlabel="round")
    ax[1, 0].legend(fontsize=8)

    for key in ("approx_kl", "clip_fraction", "explained_variance"):
        ax[1, 1].plot(rounds, [x[key] for x in h], label=key)
    ax[1, 1].set(title="PPO health", xlabel="round")
    ax[1, 1].legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_test(test: dict, comparison_path: Path, traces_path: Path, behaviour_path: Path) -> None:
    seeds = [s for s in test if all(m in test[s] for m in METHODS)]
    if not seeds:
        return
    colours = {"wfm": "tab:green", "ga": "tab:red", "rl": "tab:blue"}
    x = np.arange(len(seeds))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, (key, title, log) in enumerate([("crosstalk", "Final crosstalk (%)", True), ("efficiency", "Efficiency (%)", False),
                                           ("worst_crosstalk", "Worst-mode crosstalk (%)", True)]):
        for j, m in enumerate(METHODS):
            ax[i].plot(x + (j - 1) * 0.2, [100 * test[s][m]["final"][key] for s in seeds], "o", color=colours[m], label=m.upper())
        ax[i].set(title=title, xticks=x, xticklabels=[str(s) for s in seeds], xlabel="test problem (seed)", yscale="log" if log else "linear")
        ax[i].grid(alpha=0.3, which="both")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(comparison_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, s in enumerate(seeds):
        for m in ("ga", "rl"):
            t = test[s][m]["trace"]
            ax.plot(t["propagations"][1:], [100 * c for c in t["crosstalk"][1:]], color=colours[m], alpha=0.5,
                    label=m.upper() if i == 0 else None)
    ax.set(title="Padded crosstalk during design", xlabel="design cost (propagations)", ylabel="%", yscale="log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(traces_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    panels = [("step_scale", "Step size (relative to the authors')", True), ("beta", "beta (crosstalk penalty)", False),
              ("gamma", "gamma (background weight)", False), ("focus", "focus strength (-1 = authors' rule)", False)]
    for a, (key, title, log) in zip(ax.flat, panels):
        for s in seeds:
            st = test[s]["rl"]["settings"]
            a.plot(st["budget_used"], st[key], color="tab:blue", alpha=0.5)
        a.set(title=title, xlabel="design budget used", yscale="log" if log else "linear")
    a = ax.flat[4]
    for k, p in enumerate(INTERVENTIONS):
        used = [b for s in seeds for b, q in zip(test[s]["rl"]["settings"]["budget_used"], test[s]["rl"]["settings"]["perturbation"]) if q == p]
        a.scatter(used, [k] * len(used), s=12)
    a.set(title="Interventions (all test problems)", xlabel="design budget used", yticks=range(len(INTERVENTIONS)),
          yticklabels=INTERVENTIONS, ylim=(-0.5, len(INTERVENTIONS) - 0.5))
    ax.flat[5].axis("off")
    for a in ax.flat[:5]:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(behaviour_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    cli = parse_args()
    if cli.resume:
        folder = cli.resume
        checkpoint = torch.load(folder / "checkpoint.pt", weights_only=True)
        args = {**checkpoint["state"]["args"], "rounds": cli.rounds, "device": cli.device}
    else:
        folder = run_folder(cli.out_root, RUN_NAME)
        checkpoint = None
        args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cli).items() if k != "resume"}
    log_path = folder / "run.log"
    torch.manual_seed(args["seed"])

    device = torch.device(args["device"])
    dtype = torch.complex64 if args["single"] else torch.complex128
    system = SystemConfig(n_px=args["n_px"], n_planes=args["planes"])
    env_cfg = EnvConfig(chunk_iterations=args["chunk"], budget_iterations=args["iterations"])
    ppo_cfg = PPOConfig(episodes_per_round=args["episodes_per_round"])
    env = MPLCEnv(MPLC(system, device, dtype), env_cfg)
    base = load_speckle_sorter(Path(args["data"]), args["n_modes"], args["n_px"], device, dtype)

    model = ActorCritic(len(OBSERVATION_NAMES), ppo_cfg.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_cfg.learning_rate)
    norm = ObservationNorm(len(OBSERVATION_NAMES))
    state = {"args": args, "round": 0, "train_episodes": 0, "history": [], "validation_baseline": None, "best_validation": None}
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        norm.load_state_dict(checkpoint["obs_norm"])
        state = {**checkpoint["state"], "args": args}

    run_info = {
        "started": now(), "finished": "", "phase": "", "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "host": platform.node(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__, "dtype": str(dtype).replace("torch.", ""),
        "N": args["n_modes"], "M": args["planes"], "design_budget_propagations": env.budget,
        "policy_parameters": sum(p.numel() for p in model.parameters()),
    }
    test: dict[int, dict] = {}

    def save_checkpoint() -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "obs_norm": norm.state_dict(),
                    "state": state}, folder / "checkpoint.pt")

    def log(phase: str) -> None:
        run_info["phase"] = phase
        files = sorted(p.name for p in folder.iterdir() if p != log_path)
        write_log(log_path, run_info, args, system, env_cfg, ppo_cfg, state, test, files)

    def validate(policy: ActorCritic | None) -> list[float]:
        return [play_episode(env, problem(base, s), policy, norm, deterministic=True)["final"]["crosstalk"]
                for s in args["validation_seeds"]]

    try:
        # 1. baseline
        if state["validation_baseline"] is None:
            log("baseline: plain GA on the validation problems")
            state["validation_baseline"] = validate(None)
            save_checkpoint()

        # 2. training
        while state["round"] < args["rounds"]:
            log(f"training round {state['round'] + 1} of {args['rounds']}")
            start = time.perf_counter()
            episodes = []
            for _ in range(args["episodes_per_round"]):
                seed = TRAIN_SEED_START + state["train_episodes"]
                episodes.append(play_episode(env, problem(base, seed), model, norm, learn=True))
                state["train_episodes"] += 1
            stats = ppo_update(model, optimizer, training_batch(episodes, ppo_cfg), ppo_cfg)
            state["round"] += 1

            validation = None
            if state["round"] % args["validate_every"] == 0 or state["round"] == args["rounds"]:
                validation = float(np.mean(validate(model)))
                if state["best_validation"] is None or validation < state["best_validation"]:
                    state["best_validation"] = validation
                    torch.save({"model": model.state_dict(), "obs_norm": norm.state_dict(), "round": state["round"],
                                "observation_names": OBSERVATION_NAMES}, folder / "policy_best.pt")

            decisions = sum(len(e["settings"]["focus"]) for e in episodes)
            state["history"].append({
                "round": state["round"], "episodes": state["train_episodes"],
                "mean_return": float(np.mean([e["return"] for e in episodes])),
                "mean_final_crosstalk": float(np.mean([e["final"]["crosstalk"] for e in episodes])),
                **{key: float(np.mean([e["interventions"][p] for e in episodes]))
                   for key, p in [("kicks", "kick"), ("wfm_sweeps", "wfm_sweep"), ("reverts", "revert_to_best")]},
                "focus_share": sum(f >= 0 for e in episodes for f in e["settings"]["focus"]) / decisions,
                "final_step_scale": float(np.mean([e["settings"]["step_scale"][-1] for e in episodes])),
                **{k: stats[k] for k in ("entropy", "approx_kl", "clip_fraction", "explained_variance")},
                "validation_crosstalk": validation,
                "minutes": (time.perf_counter() - start) / 60,
            })
            save_checkpoint()
            plot_training(state, folder / "training_curves.png")

        # 3. test: the best policy (or the latest, if none was validated) against plain GA and WFM
        best = ActorCritic(len(OBSERVATION_NAMES), ppo_cfg.hidden)
        best_norm = ObservationNorm(len(OBSERVATION_NAMES))
        source = folder / "policy_best.pt" if (folder / "policy_best.pt").exists() else None
        if source:
            saved = torch.load(source, weights_only=True)
            best.load_state_dict(saved["model"])
            best_norm.load_state_dict(saved["obs_norm"])
            best_round = saved["round"]
        else:
            best.load_state_dict(model.state_dict())
            best_norm.load_state_dict(norm.state_dict())
            best_round = state["round"]
        for seed in args["test_seeds"]:
            test[seed] = {}
            for method in METHODS:
                path = folder / f"test_{method}_seed{seed}.pt"
                record = torch.load(path, weights_only=True) if path.exists() else None
                # GA and WFM never change; an RL result is redone if a better policy was found since.
                if record is None or (method == "rl" and record["policy_round"] != best_round):
                    log(f"test: {method} on problem {seed}")
                    task = problem(base, seed)
                    if method == "wfm":
                        record = run_wfm_design(env, task)
                    else:
                        record = strip(play_episode(env, task, best if method == "rl" else None, best_norm, deterministic=True))
                    if method == "rl":
                        record["policy_round"] = best_round
                    torch.save(record, path)
                test[seed][method] = record
            log(f"test: problem {seed} done")

        # 4. figures
        plot_training(state, folder / "training_curves.png")
        plot_test(test, folder / "test_comparison.png", folder / "test_traces.png", folder / "policy_behaviour.png")
    finally:
        run_info["finished"] = now()
        log("finished" if all(len(test.get(s, {})) == len(METHODS) for s in args["test_seeds"]) else "stopped")


if __name__ == "__main__":
    main()
