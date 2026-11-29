"""Train the RL controller (PPO, rl/ppo.py) on the speckle sorter (55 modes, 5 planes by default), then
test it against plain GA and WFM on problems it never saw.

Research question (rl/ga_comparison.py): at the same design cost, can a controller that steers GA produce
designs that are at least as good as plain GA on every metric (crosstalk, efficiency, worst-mode
crosstalk, speed) and better on at least one?

What the controller is trained for (--reward):
  beat_ga    the research question itself: the score = the smallest margin over plain GA on the four
             metrics; a positive score means better than GA on all of them
  crosstalk  the final crosstalk only (the first run, job 1355); the other metrics are only measured
Either way, the test measures all four metrics against plain GA on the same problems.

Phases (a stopped run continues with --resume; finished work is not repeated):
  1. baseline   plain GA on the validation problems: its curve is the reference "GA" during training
  2. training   rounds of: play `episodes_per_round` episodes on new training problems with the current
                policy, then one PPO update. Every `validate_every` rounds the policy plays the
                validation problems deterministically and is compared with plain GA on the same
                problems; the best one is kept (policy_best.pt).
  3. test       the best policy, plain GA and WFM on the test problems. Problem 0 is the authors'
                original set (the Stage A design, wfm_vs_ga_sorter, N=55, M=5); the others are new.
  4. figures
Everything runs in one process on one device: the designs on the GPU, the small networks on the CPU.

All designs get the same design cost: plain GA's for `iterations` iterations (45,005 propagations at 5
planes); the controller's interventions are paid from it. WFM runs 1000 iterations as in Stage A.

Problem seeds (make_instance), kept apart so that no decision is taken on test problems:
  1-10 development (Stage A), 100+ validation, 0 and 200+ test, 10000+ training.

Everything goes into one folder, outputs/train_rl_controller_<reward>_<date_time>[_job<id>]/:
  run.log                    every number (fixed structure, rewritten after every round and after the test)
  checkpoint.pt              all that is needed to resume: networks, optimiser, observation scaling, history
  policy_best.pt             the trained controller: network weights + observation scaling + its round
  test_<method>_seed<k>.pt   trace, chosen settings, final metrics and masks of each test design
  test_margins.png           THE answer: RL's margin over plain GA on each metric, per test problem
  training_curves.png        return, crosstalk, margins over GA, interventions, PPO health, per round
  test_comparison.png        final crosstalk, efficiency and worst mode per test problem: WFM, GA, RL
  test_traces.png            padded crosstalk against design cost, GA vs RL, every test problem
  policy_behaviour.png       what the controller does during a design

Examples:
    python train_rl_controller.py --reward beat_ga
    python train_rl_controller.py --resume outputs/train_rl_controller_beat_ga_2026-11-26_1200_job1400 --rounds 100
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

from mplc.algorithms import WFMConfig, run_wfm
from mplc.optics import MPLC, SystemConfig
from mplc.run_log import git_commit, key_values, now, pct, run_folder, table
from mplc.sorter import DATA_PATH, SorterTask, evaluate_padded, load_speckle_sorter, problem
from rl.env import PERTURBATIONS, REWARDS, EnvConfig, MPLCEnv, observation_names
from rl.ga_comparison import METRICS, GACurve, margins, margins_against, score, summary_table, verdict
from rl.ppo import ActorCritic, ObservationNorm, PPOConfig, play_episode, ppo_update, training_batch

RUN_NAME = "train_rl_controller"
TRAIN_SEED_START = 10_000
METHODS = ["wfm", "ga", "rl"]
INTERVENTIONS = PERTURBATIONS[1:]

TRAINING_COLUMNS = [
    "round", "episodes", "mean_return", "final_crosstalk_pct", *[f"margin_{m}" for m in METRICS], "score",
    "kicks", "wfm_sweeps", "reverts", "focus_share", "final_step_scale",
    "entropy", "approx_kl", "clip_fraction", "explained_variance", "validation_crosstalk_pct", "validation_score", "minutes",
]
TEST_COLUMNS = [
    "seed", "method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "loc_fidelity_pct", "propagations",
    *[f"margin_{m}" for m in METRICS], "score", "kicks", "wfm_sweeps", "reverts",
]
DEFINITIONS = [
    "crosstalk/efficiency/fidelity: padded (no FFT wrap-around), in %, mode averages unless 'worst'",
    "margin_<metric>: log-ratio over plain GA, > 0 = better than GA (+0.01 ~ 1% better); speed = average over all pauses of ln(C_GA / C) at equal design cost",
    "score: the smallest of the four margins; >= 0 means at least as good as plain GA on every metric",
    "training rows: averages over the round's training episodes (sampled actions), margins against the reference GA curve (plain GA averaged over the validation problems)",
    "validation_*: the deterministic policy on the validation problems, margins against plain GA on the same problems",
    "test margins: RL against plain GA on the same test problem",
    "return: sum of the episode's rewards (crosstalk reward: ln(start / final crosstalk); beat_ga reward: the final score)",
    "kicks/wfm_sweeps/reverts: per episode; focus_share: fraction of decisions with the focus mode weighting; final_step_scale: step size at the end, relative to the authors'",
    "wfm: 1000 iterations as in Stage A (its propagations are its own cost)",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reward", choices=REWARDS, default="beat_ga")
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
    p.add_argument("--test-seeds", type=int, nargs="+", default=None,
                   help="default: 0 and 200-209; with --resume, the test problems to (also) run, e.g. 0 200-229 for 30")
    p.add_argument("--seed", type=int, default=0, help="network initialisation and action sampling")
    p.add_argument("--single", action="store_true", help="complex64 instead of complex128 (halves memory)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ---------------------------------------------------------------- playing designs

class DesignPlayer:
    """Plays designs on one device; the simulator, the environment and the problem data are built once.

    A job is one design:
      {"kind": "plain" | "policy" | "wfm", "seed": problem seed, "deterministic": bool, "keep": what to keep}
      plain    the authors' GA through the environment (Action() at every decision)
      policy   the controller; sampled actions while training, deterministic for validation and test
      wfm      wavefront matching, 1000 iterations as in Stage A
    keep: "decisions" (what PPO needs), "masks" (test designs) or "trace" (only the metrics).
    """

    def __init__(self, args: dict, device: torch.device):
        dtype = torch.complex64 if args["single"] else torch.complex128
        system = SystemConfig(n_px=args["n_px"], n_planes=args["planes"])
        env_cfg = EnvConfig(chunk_iterations=args["chunk"], budget_iterations=args["iterations"], reward=args["reward"])
        self.env = MPLCEnv(MPLC(system, device, dtype), env_cfg)
        self.base = load_speckle_sorter(Path(args["data"]), args["n_modes"], args["n_px"], device, dtype)
        self.device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    def play(self, jobs: list[dict], model: ActorCritic, norm: ObservationNorm, ga_curve: GACurve | None) -> list[dict]:
        self.env.ga_curve = ga_curve
        return [self._play(job, model, norm) for job in jobs]

    def _play(self, job: dict, model: ActorCritic, norm: ObservationNorm) -> dict:
        task = problem(self.base, job["seed"])
        if job["kind"] == "wfm":
            return self._wfm(task)
        policy = model if job["kind"] == "policy" else None
        record = play_episode(self.env, task, policy, norm, deterministic=job["deterministic"],
                              keep_decisions=job["keep"] == "decisions")
        if job["keep"] != "masks":
            record.pop("masks")
        return record

    def _wfm(self, task: SorterTask) -> dict:
        mplc = self.env.mplc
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


# ---------------------------------------------------------------- comparing with GA

def mean_margins(records: list[dict], ga: GACurve) -> dict[str, float]:
    per_design = [margins(r["trace"], ga) for r in records]
    mean = {m: float(np.mean([d[m] for d in per_design])) for m in METRICS}
    mean["score"] = float(np.mean([score(d) for d in per_design]))
    return mean


# ---------------------------------------------------------------- log

def _fmt(value, spec: str) -> str:
    return "" if value is None else format(value, spec)


def training_row(h: dict) -> list[str]:
    return ([str(h["round"]), str(h["episodes"]), _fmt(h.get("mean_return"), ".4f"), pct(h["mean_final_crosstalk"])]
            + [_fmt(h.get(f"margin_{m}"), "+.4f") for m in METRICS] + [_fmt(h.get("score"), "+.4f")]
            + [_fmt(h.get(k), f) for k, f in [("kicks", ".2f"), ("wfm_sweeps", ".2f"), ("reverts", ".2f"), ("focus_share", ".3f"),
                                              ("final_step_scale", ".3f"), ("entropy", ".3f"), ("approx_kl", ".4f"),
                                              ("clip_fraction", ".3f"), ("explained_variance", ".3f")]]
            + ["" if h.get("validation_crosstalk") is None else pct(h["validation_crosstalk"]),
               _fmt(h.get("validation_score"), "+.4f"), _fmt(h.get("minutes"), ".1f")])


def test_rows(test: dict) -> list[list[str]]:
    rows = []
    for seed, by_method in test.items():
        for method in METHODS:
            if method not in by_method:
                continue
            r, f = by_method[method], by_method[method]["final"]
            m = margins_against(r, by_method["ga"]) if method == "rl" and "ga" in by_method else None
            n = r["interventions"]
            rows.append([str(seed), method, pct(f["crosstalk"]), pct(f["efficiency"]), pct(f["worst_crosstalk"]),
                         pct(f["loc_fidelity"]), str(r["propagations"])]
                        + [_fmt(m and m[k], "+.4f") for k in METRICS] + [_fmt(m and score(m), "+.4f")]
                        + [str(n.get(p, "")) for p in INTERVENTIONS])
    return rows


def test_summary(test: dict) -> list[str]:
    """The answer to the research question on the test problems: RL against plain GA, metric by metric."""
    seeds = [s for s in test if all(m in test[s] for m in METHODS)]
    if not seeds:
        return ["(no test problem finished for all methods yet)"]
    per_problem = [margins_against(test[s]["rl"], test[s]["ga"]) for s in seeds]
    lines = table(*summary_table(per_problem)) + [""] + ["rl " + line for line in verdict(per_problem)]
    wfm = [test[s]["rl"]["final"]["crosstalk"] / test[s]["wfm"]["final"]["crosstalk"] for s in seeds]
    lines += ["(wilcoxon_p: two-sided signed-rank test of the margins against 0; the plan's threshold is p < 0.01)",
              f"rl crosstalk / wfm crosstalk: median {np.median(wfm):.3f}"]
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
    baseline = state.get("validation_ga") or {}
    lines += ["[validation_baseline]  plain GA on the validation problems"]
    lines += table(["seed", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct"],
                   [[str(s), pct(t["crosstalk"][-1]), pct(t["efficiency"][-1]), pct(t["worst_crosstalk"][-1])]
                    for s, t in baseline.items()]) + [""]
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
    fig, ax = plt.subplots(2, 3, figsize=(17, 8))

    ax[0, 0].plot(rounds, [x.get("mean_return") for x in h], "o-", ms=3)
    ax[0, 0].set(title="Mean episode return", xlabel="round")

    ax[0, 1].plot(rounds, [100 * x["mean_final_crosstalk"] for x in h], "o", ms=3, alpha=0.5, label="training (sampled actions)")
    val = [(x["round"], 100 * x["validation_crosstalk"]) for x in h if x.get("validation_crosstalk") is not None]
    if val:
        ax[0, 1].plot(*zip(*val), "s-", label="validation (deterministic)")
    if state.get("validation_ga"):
        ga = np.mean([t["crosstalk"][-1] for t in state["validation_ga"].values()])
        ax[0, 1].axhline(100 * ga, color="tab:red", ls="--", label="plain GA (validation)")
    ax[0, 1].set(title="Final padded crosstalk (%)", xlabel="round")
    ax[0, 1].legend(fontsize=8)

    for m in METRICS:
        ax[0, 2].plot(rounds, [x.get(f"margin_{m}") for x in h], label=m)
    ax[0, 2].plot(rounds, [x.get("score") for x in h], "k-", lw=2, label="score (smallest)")
    val = [(x["round"], x["validation_score"]) for x in h if x.get("validation_score") is not None]
    if val:
        ax[0, 2].plot(*zip(*val), "ks", label="validation score")
    ax[0, 2].axhline(0, color="grey", lw=0.8)
    ax[0, 2].set(title="Margins over plain GA (> 0 = better)", xlabel="round")
    ax[0, 2].legend(fontsize=7)

    for key, label in [("kicks", "kicks"), ("wfm_sweeps", "WFM sweeps"), ("reverts", "reverts")]:
        ax[1, 0].plot(rounds, [x.get(key) for x in h], label=label)
    ax[1, 0].set(title="Interventions per episode", xlabel="round")
    ax[1, 0].legend(fontsize=8)

    ax[1, 1].plot(rounds, [x.get("final_step_scale") for x in h], label="step size at the end")
    ax[1, 1].plot(rounds, [x.get("focus_share") for x in h], label="share of decisions with focus")
    ax[1, 1].set(title="Settings", xlabel="round")
    ax[1, 1].legend(fontsize=8)

    for key in ("approx_kl", "clip_fraction", "explained_variance"):
        ax[1, 2].plot(rounds, [x.get(key) for x in h], label=key)
    ax[1, 2].set(title="PPO health", xlabel="round")
    ax[1, 2].legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_test(test: dict, folder: Path) -> None:
    seeds = [s for s in test if all(m in test[s] for m in METHODS)]
    if not seeds:
        return
    colours = {"wfm": "tab:green", "ga": "tab:red", "rl": "tab:blue"}
    x = np.arange(len(seeds))
    labels = [str(s) for s in seeds]

    # The answer: margins over GA per test problem.
    per_problem = [margins_against(test[s]["rl"], test[s]["ga"]) for s in seeds]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for j, m in enumerate(METRICS):
        ax.plot(x + (j - 1.5) * 0.15, [p[m] for p in per_problem], "o", label=m)
    ax.plot(x, [score(p) for p in per_problem], "k_", ms=20, mew=2, label="score (smallest margin)")
    ax.axhline(0, color="grey", lw=1)
    ax.set(title="RL against plain GA on each test problem (> 0: RL better; all >= 0: RL at least as good on every metric)",
           xticks=x, xticklabels=labels, xlabel="test problem (seed)", ylabel="margin  (log-ratio)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "test_margins.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, (key, title, log) in enumerate([("crosstalk", "Final crosstalk (%)", True), ("efficiency", "Efficiency (%)", False),
                                           ("worst_crosstalk", "Worst-mode crosstalk (%)", True)]):
        for j, m in enumerate(METHODS):
            ax[i].plot(x + (j - 1) * 0.2, [100 * test[s][m]["final"][key] for s in seeds], "o", color=colours[m], label=m.upper())
        ax[i].set(title=title, xticks=x, xticklabels=labels, xlabel="test problem (seed)", yscale="log" if log else "linear")
        ax[i].grid(alpha=0.3, which="both")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(folder / "test_comparison.png", dpi=150)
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
    fig.savefig(folder / "test_traces.png", dpi=150)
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
          yticklabels=INTERVENTIONS, ylim=(-0.5, len(INTERVENTIONS) - 0.5), xlim=(0, 1))
    ax.flat[5].axis("off")
    for a in ax.flat[:5]:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "policy_behaviour.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def job(kind: str, seed: int, deterministic: bool = True, keep: str = "trace") -> dict:
    return {"kind": kind, "seed": seed, "deterministic": deterministic, "keep": keep}


def main() -> None:
    cli = parse_args()
    if cli.resume:
        folder = cli.resume
        checkpoint = torch.load(folder / "checkpoint.pt", weights_only=True)
        saved = {"reward": "crosstalk", **checkpoint["state"]["args"]}   # runs before --reward existed trained on crosstalk
        saved.pop("workers", None)   # runs from when episodes could be played on several GPUs
        args = {**saved, "rounds": cli.rounds, "device": cli.device}
        if cli.test_seeds is not None:   # e.g. more test problems for a finished run; finished ones are reused
            args["test_seeds"] = sorted(set(saved["test_seeds"]) | set(cli.test_seeds))
    else:
        folder = run_folder(cli.out_root, f"{RUN_NAME}_{cli.reward}")
        checkpoint = None
        args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cli).items() if k != "resume"}
        args["test_seeds"] = cli.test_seeds or [0] + list(range(200, 210))
    log_path = folder / "run.log"
    torch.manual_seed(args["seed"])

    ppo_cfg = PPOConfig(episodes_per_round=args["episodes_per_round"])
    system = SystemConfig(n_px=args["n_px"], n_planes=args["planes"])
    env_cfg = EnvConfig(chunk_iterations=args["chunk"], budget_iterations=args["iterations"], reward=args["reward"])
    n_obs = len(observation_names(args["reward"]))
    model = ActorCritic(n_obs, ppo_cfg.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_cfg.learning_rate)
    norm = ObservationNorm(n_obs)
    state = {"args": args, "round": 0, "train_episodes": 0, "history": [], "validation_ga": None, "best_validation": None}
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        norm.load_state_dict(checkpoint["obs_norm"])
        state = {**state, **checkpoint["state"], "args": args}

    player = DesignPlayer(args, torch.device(args["device"]))
    run_info = {
        "started": now(), "finished": "", "phase": "", "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "host": platform.node(),
        "device": player.device_name, "torch": torch.__version__, "single_precision": args["single"],
        "reward": args["reward"], "N": args["n_modes"], "M": args["planes"],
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

    try:
        # 1. baseline: plain GA on the validation problems, and the reference GA curve from it
        if state.get("validation_ga") is None:
            log("baseline: plain GA on the validation problems")
            records = player.play([job("plain", s) for s in args["validation_seeds"]], model, norm, None)
            state["validation_ga"] = {s: r["trace"] for s, r in zip(args["validation_seeds"], records)}
            save_checkpoint()
        ga_curve = GACurve.average(list(state["validation_ga"].values()))

        # 2. training
        while state["round"] < args["rounds"]:
            log(f"training round {state['round'] + 1} of {args['rounds']}")
            start = time.perf_counter()
            seeds = range(TRAIN_SEED_START + state["train_episodes"], TRAIN_SEED_START + state["train_episodes"] + args["episodes_per_round"])
            episodes = player.play([job("policy", s, deterministic=False, keep="decisions") for s in seeds], model, norm, ga_curve)
            for e in episodes:
                for s in e["steps"]:
                    norm.update(s["raw_obs"])   # after playing: every decision this round used the same scaling
            stats = ppo_update(model, optimizer, training_batch(episodes, ppo_cfg), ppo_cfg)
            state["train_episodes"] += len(episodes)
            state["round"] += 1

            validation = None
            if state["round"] % args["validate_every"] == 0 or state["round"] == args["rounds"]:
                records = player.play([job("policy", s) for s in args["validation_seeds"]], model, norm, ga_curve)
                per_problem = [margins(r["trace"], GACurve.from_trace(state["validation_ga"][s]))
                               for s, r in zip(args["validation_seeds"], records)]
                validation = {"crosstalk": float(np.mean([r["final"]["crosstalk"] for r in records])),
                              "score": float(np.mean([score(m) for m in per_problem]))}
                # What counts as best follows the reward: the lowest crosstalk, or the highest score over GA.
                key = -validation["crosstalk"] if args["reward"] == "crosstalk" else validation["score"]
                if state["best_validation"] is None or key > state["best_validation"]:
                    state["best_validation"] = key
                    torch.save({"model": model.state_dict(), "obs_norm": norm.state_dict(), "round": state["round"],
                                "observation_names": observation_names(args["reward"]), "reward": args["reward"]},
                               folder / "policy_best.pt")

            decisions = sum(len(e["settings"]["focus"]) for e in episodes)
            state["history"].append({
                "round": state["round"], "episodes": state["train_episodes"],
                "mean_return": float(np.mean([e["return"] for e in episodes])),
                "mean_final_crosstalk": float(np.mean([e["final"]["crosstalk"] for e in episodes])),
                **{(k if k == "score" else f"margin_{k}"): v for k, v in mean_margins(episodes, ga_curve).items()},
                **{key: float(np.mean([e["interventions"][p] for e in episodes]))
                   for key, p in [("kicks", "kick"), ("wfm_sweeps", "wfm_sweep"), ("reverts", "revert_to_best")]},
                "focus_share": sum(f >= 0 for e in episodes for f in e["settings"]["focus"]) / decisions,
                "final_step_scale": float(np.mean([e["settings"]["step_scale"][-1] for e in episodes])),
                **{k: stats[k] for k in ("entropy", "approx_kl", "clip_fraction", "explained_variance")},
                "validation_crosstalk": validation and validation["crosstalk"],
                "validation_score": validation and validation["score"],
                "minutes": (time.perf_counter() - start) / 60,
            })
            save_checkpoint()
            plot_training(state, folder / "training_curves.png")

        # 3. test: the best policy (or the latest, if none was validated) against plain GA and WFM
        best, best_norm, best_round = model, norm, state["round"]
        if (folder / "policy_best.pt").exists():
            saved_policy = torch.load(folder / "policy_best.pt", weights_only=True)
            best, best_norm = ActorCritic(n_obs, ppo_cfg.hidden), ObservationNorm(n_obs)
            best.load_state_dict(saved_policy["model"])
            best_norm.load_state_dict(saved_policy["obs_norm"])
            best_round = saved_policy["round"]

        kinds = {"wfm": "wfm", "ga": "plain", "rl": "policy"}
        todo = []
        for seed in args["test_seeds"]:
            test[seed] = {}
            for method in METHODS:
                path = folder / f"test_{method}_seed{seed}.pt"
                record = torch.load(path, weights_only=True) if path.exists() else None
                # GA and WFM never change; an RL result is redone if a better policy was found since.
                if record is None or (method == "rl" and record["policy_round"] != best_round):
                    todo.append((seed, method))
                else:
                    test[seed][method] = record
        if todo:
            log(f"test: {len(todo)} designs")
            records = player.play([job(kinds[m], s, keep="masks") for s, m in todo], best, best_norm, ga_curve)
            for (seed, method), record in zip(todo, records):
                record.pop("steps", None)
                if method == "rl":
                    record["policy_round"] = best_round
                torch.save(record, folder / f"test_{method}_seed{seed}.pt")
                test[seed][method] = record

        # 4. figures
        plot_training(state, folder / "training_curves.png")
        plot_test(test, folder)
    finally:
        run_info["finished"] = now()
        log("finished" if all(len(test.get(s, {})) == len(METHODS) for s in args["test_seeds"]) else "stopped")


if __name__ == "__main__":
    main()
