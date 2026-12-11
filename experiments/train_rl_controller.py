"""Train the RL controller (PPO, rl/ppo.py) on the speckle sorter (55 modes, 5 planes by default), then
test it against plain GA and WFM on problems it never saw.

Research question (CLAUDE.md): at the same design cost, can a controller that steers GA design sorters
with less crosstalk than the methods in use at the same light (below tuned GA's crosstalk-against-light curve)?

What the controller is trained for (--reward, rl/env.py):
  crosstalk_keep_efficiency  the sorter's rule: the smaller of the crosstalk and efficiency margins
                             over plain GA, so crosstalk is pushed with efficiency as a floor
  crosstalk                  the final crosstalk only (job 1355); efficiency is only measured
  beat_ga                    at least as good as plain GA on all four metrics (crosstalk, efficiency,
                             worst-mode crosstalk, speed), i.e. the smallest of those margins (job 1721)
  below_curve                less crosstalk than tuned GA at the same light: how far the design ends below
                             tuned GA's crosstalk-against-light curve, read from the beta sweep at this size
                             (outputs/baselines/<N>modes_<M>masks, baselines.py --tune-beta). The question
                             since 2026-12-04: more beta buys less crosstalk with light, so that is no gain
Whatever it is trained for, everything is measured: crosstalk, efficiency, worst mode and fidelity,
during training, during validation, and against plain GA and WFM on the test problems.

Phases (running the same command again continues the run; finished work is not repeated):
  1. baseline   plain GA on the validation problems: its curve is the reference "GA" during training
  2. training   rounds of: play `episodes_per_round` episodes on new training problems with the current
                policy, then one PPO update. Every `validate_every` rounds the policy plays the
                validation problems deterministically and is compared with plain GA on the same
                problems; the best one is kept (policy_best.pt).
  3. test       the best policy, plain GA and WFM on the test problems. Problem 0 is the authors'
                original set (the Stage A design, N=55, M=5); the others are new.
  4. figures    experiments/compare_methods.py on this run, written into its folder
Everything runs in one process on one device: the designs on the GPU (rl/designs.py), the small
networks on the CPU.

Starting from a trained controller (--init-policy outputs/<run>/policy_best.pt), e.g. at another size:
  --rounds 0   no training: the trained controller as it is, on new problems (zero-shot transfer)
  --rounds N   N rounds of training first (fine-tuning)
How beta is chosen and the observation scaling come from the saved controller, and so does the reward
unless --reward names another one. With another reward the controller sees other margins: it keeps every
learned weight, and the new margins enter with zero weight, so it starts out playing exactly as it did.

Beta (--beta-max): since 2026-12-03 the controller chooses beta on a log2 scale, up to 64 by default.
Before, it chose beta itself, capped at 5 (jobs 1355 and 1721); their folders have no _beta-max suffix,
and `--beta-max 5` continues them.
Where it starts (--beta-start): an untrained controller plays the authors' GA (beta 2). With
`--beta-start tuned` it plays tuned GA instead, the best constant beta of baselines.py --tune-beta at this
size, so training does not spend its rounds finding what a short sweep finds, and anything it learns
beyond that is a gain over tuned GA. (Job 1355 moved beta only from 2 to 3.3 in its 60 rounds.)

A run is named for what it is, outputs/rl_<reward>_<N>modes_<M>masks[_beta-max<b>][_beta-start<b>][_no_retraining|_fine_tuned][_seed<k>]/,
and running the same command again continues it: the checkpoint is picked up, finished test designs are
kept, and `--rounds 100` or more `--test-seeds` simply carry on from where the run stopped.

All designs get the same design cost: plain GA's for `iterations` iterations (45,005 propagations at 5
planes); the controller's interventions are paid from it. WFM runs 1000 iterations as in Stage A.

Problem seeds (make_instance), kept apart so that no decision is taken on test problems:
  1-10 development (Stage A, tuned GA), 100+ validation, 0 and 200+ test, 10000+ training.

Everything goes into one folder, outputs/rl_<reward>_<N>modes_<M>masks[...]/ (e.g. rl_crosstalk_55modes_5masks_beta-max64):
  run.log                    every number (fixed structure, rewritten after every round and after the test)
  checkpoint.pt              all that is needed to resume: networks, optimiser, observation scaling, history
  policy_best.pt             the trained controller: network weights + observation scaling + its round
  test_<method>_seed<k>.pt   trace, chosen settings, final metrics and masks of each test design
  training_curves.png        return, every metric (training and validation, with plain GA's level), margins over
                             GA, interventions, settings, PPO health, per round
  analysis.log, *.png        the test, by compare_methods.py (crosstalk_vs_light.png is THE answer)

Examples (from the project root):
    python -m experiments.train_rl_controller
    python -m experiments.train_rl_controller --rounds 100                      # continue the same run further
    python -m experiments.train_rl_controller --test-seeds 0 200 201 ... 229    # add test problems to it
    python -m experiments.train_rl_controller --init-policy outputs/<run>/policy_best.pt --n-modes 40 --planes 4 --rounds 0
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

from experiments.baselines import light_curve, tuned_beta
from experiments.compare_methods import analyse
from mplc.optics import SystemConfig
from mplc.run_log import git_commit, key_values, now, pct, run_folder, table
from mplc.sorter import DATA_PATH
from rl.designs import DesignPlayer, design_job
from rl.env import CURVE_REWARD, PERTURBATIONS, REWARD_METRICS, REWARDS, EnvConfig, observation_names
from rl.ga_comparison import METRICS, GACurve, LightCurve, margins, margins_against, score, summary_table, verdict
from rl.ppo import BETA_MAX, ActorCritic, ObservationNorm, PPOConfig, ppo_update, training_batch

RUN_NAME = "rl"   # the folder is rl_<reward>_<N>modes_<M>masks; the script keeps its descriptive name
# What runs and controllers from older code did not save: job 1355 trained on crosstalk before --reward
# existed, and every controller before 2026-12-03 chose beta itself (not its log2), capped at 5.
OLD_POLICY_DEFAULTS = {"reward": "crosstalk", "beta_max": 5.0, "log2_beta": False, "beta_start": 2.0}
TRAIN_SEED_START = 10_000
DEFAULT_TEST_SEEDS = [0] + list(range(200, 210))
METHODS = ["wfm", "ga", "rl"]
KINDS = {"wfm": "wfm", "ga": "plain", "rl": "policy"}
INTERVENTIONS = PERTURBATIONS[1:]

TRAINING_COLUMNS = [
    "round", "episodes", "mean_return", "final_crosstalk_pct", "final_efficiency_pct", "final_worst_crosstalk_pct",
    "final_fidelity_pct", *[f"margin_{m}" for m in METRICS], "score",
    "kicks", "wfm_sweeps", "reverts", "focus_share", "final_step_scale",
    "entropy", "approx_kl", "clip_fraction", "explained_variance",
    "validation_crosstalk_pct", "validation_efficiency_pct", "validation_worst_crosstalk_pct", "validation_fidelity_pct",
    "validation_score", "validation_reward_score", "minutes",
]
VALIDATION_METRICS = {"crosstalk": "crosstalk", "efficiency": "efficiency", "worst_crosstalk": "worst_crosstalk",
                      "fidelity": "loc_fidelity"}
TEST_COLUMNS = [
    "seed", "method", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "loc_fidelity_pct", "propagations",
    *[f"margin_{m}" for m in METRICS], "score", "kicks", "wfm_sweeps", "reverts",
]
DEFINITIONS = [
    "crosstalk/efficiency/fidelity: padded (no FFT wrap-around), in %, mode averages unless 'worst'",
    "margin_<metric>: log-ratio over plain GA, > 0 = better than GA (+0.01 ~ 1% better); speed = average over all pauses of ln(C_GA / C) at equal design cost",
    "score: the smallest of the four margins; >= 0 means at least as good as plain GA on every metric",
    "validation_reward_score: the smallest margin over the metrics this run's reward is made of (rl/env.py REWARD_METRICS); it picks the best policy",
    "training rows: averages over the round's training episodes (sampled actions), margins against the reference GA curve (plain GA averaged over the validation problems)",
    "validation_*: the deterministic policy on the validation problems, margins against plain GA on the same problems",
    "test margins: RL against plain GA on the same test problem",
    "return: sum of the episode's rewards (crosstalk reward: ln(start / final crosstalk); beat_ga reward: the final score)",
    "kicks/wfm_sweeps/reverts: per episode; focus_share: fraction of decisions with the focus mode weighting; final_step_scale: step size at the end, relative to the authors'",
    "wfm: 1000 iterations as in Stage A (its propagations are its own cost)",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reward", choices=REWARDS, default=None,
                   help="default crosstalk_keep_efficiency; with --init-policy, the starting controller's own")
    p.add_argument("--data", type=Path, default=DATA_PATH, help="built automatically if missing")
    p.add_argument("--out-root", type=Path, default=Path("outputs"))
    p.add_argument("--init-policy", type=Path, default=None,
                   help="start from this trained controller (a policy_best.pt); its reward too, unless --reward is given")
    p.add_argument("--beta-max", type=float, default=BETA_MAX,
                   help="the controller's highest beta (chosen on a log2 scale); runs before 2026-12-03 had 5 "
                        "and keep it when continued; a value other than the default is part of the folder name")
    p.add_argument("--beta-start", default="2",
                   help="the beta an untrained controller plays: a number (2 = the authors'), or 'tuned' = the best "
                        "constant beta of the sweep in <out-root>/baselines/<N>modes_<M>masks, so that training "
                        "starts from tuned GA; a value other than 2 is part of the folder name")
    p.add_argument("--n-modes", type=int, default=55)
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--n-px", type=int, default=700)
    p.add_argument("--iterations", type=int, default=1500, help="T_max: the budget is plain GA's cost for this many")
    p.add_argument("--chunk", type=int, default=25, help="K: GA iterations between decisions")
    p.add_argument("--rounds", type=int, default=60, help="total training rounds (can be raised when resuming; 0 = test only)")
    p.add_argument("--episodes-per-round", type=int, default=8)
    p.add_argument("--validate-every", type=int, default=5)
    p.add_argument("--validation-seeds", type=int, nargs="+", default=[100, 101])
    p.add_argument("--test-seeds", type=int, nargs="+", default=None,
                   help="default: 0 and 200-209; on a run that already exists these are added to its own")
    p.add_argument("--seed", type=int, default=0, help="network initialisation and action sampling")
    p.add_argument("--single", action="store_true", help="complex64 instead of complex128 (halves memory)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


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
    """One round. Values a run did not record (older runs recorded only crosstalk) stay empty."""
    def percent(key: str) -> str:
        return "" if h.get(key) is None else pct(h[key])

    return ([str(h["round"]), str(h["episodes"]), _fmt(h.get("mean_return"), ".4f")]
            + [percent(f"mean_final_{k}") for k in VALIDATION_METRICS]
            + [_fmt(h.get(f"margin_{m}"), "+.4f") for m in METRICS] + [_fmt(h.get("score"), "+.4f")]
            + [_fmt(h.get(k), f) for k, f in [("kicks", ".2f"), ("wfm_sweeps", ".2f"), ("reverts", ".2f"), ("focus_share", ".3f"),
                                              ("final_step_scale", ".3f"), ("entropy", ".3f"), ("approx_kl", ".4f"),
                                              ("clip_fraction", ".3f"), ("explained_variance", ".3f")]]
            + [percent(f"validation_{k}") for k in VALIDATION_METRICS]
            + [_fmt(h.get("validation_score"), "+.4f"), _fmt(h.get("validation_reward_score"), "+.4f"),
               _fmt(h.get("minutes"), ".1f")])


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
    lines += table(["seed", "crosstalk_pct", "efficiency_pct", "worst_crosstalk_pct", "fidelity_pct"],
                   [[str(s), pct(t["crosstalk"][-1]), pct(t["efficiency"][-1]), pct(t["worst_crosstalk"][-1]),
                     pct(t["fidelity"][-1]) if "fidelity" in t else ""] for s, t in baseline.items()]) + [""]
    if state.get("light_curve"):
        curve = LightCurve(**state["light_curve"])
        lines += ["[light_curve]  tuned GA's final crosstalk against light on the development problems: the reward's yardstick"]
        lines += table(["beta", "efficiency_pct", "crosstalk_pct", "crosstalk_db"],
                       [[f"{b:g}", pct(e), pct(c), f"{10 * np.log10(c):.2f}"]
                        for b, e, c in zip(curve.betas, curve.efficiency, curve.crosstalk)]) + [""]
        rows = [[str(s), method, f"{10 / np.log(10) * curve.below(r['final']['efficiency'], r['final']['crosstalk']):+.3f}"]
                for s, by_method in test.items() for method, r in by_method.items() if method in ("ga", "rl")]
        lines += ["[below_curve]  dB below that curve at the design's own efficiency (> 0 = less crosstalk than tuned "
                  "GA at the same light); the final judgement uses each test problem's own curve (compare_methods)"]
        lines += table(["seed", "method", "below_curve_db"], rows) + [""]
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
    fig, ax = plt.subplots(3, 3, figsize=(17, 12))

    ax[0, 0].plot(rounds, [x.get("mean_return") for x in h], "o-", ms=3)
    ax[0, 0].set(title="Mean episode return", xlabel="round")

    # Every metric, during training and during validation, against plain GA's level.
    panels = {"crosstalk": ax[0, 1], "efficiency": ax[1, 0], "worst_crosstalk": ax[1, 1], "fidelity": ax[1, 2]}
    titles = {"crosstalk": "Final padded crosstalk (%)", "efficiency": "Final efficiency (%)",
              "worst_crosstalk": "Final worst-mode crosstalk (%)", "fidelity": "Final fidelity (%)"}
    for key, a in panels.items():
        train = [(x["round"], 100 * x[f"mean_final_{key}"]) for x in h if x.get(f"mean_final_{key}") is not None]
        if train:
            a.plot(*zip(*train), "o", ms=3, alpha=0.5, label="training (sampled actions)")
        val = [(x["round"], 100 * x[f"validation_{key}"]) for x in h if x.get(f"validation_{key}") is not None]
        if val:
            a.plot(*zip(*val), "s-", label="validation (deterministic)")
        if state.get("validation_ga") and key in next(iter(state["validation_ga"].values())):
            ga = np.mean([t[key][-1] for t in state["validation_ga"].values()])
            a.axhline(100 * ga, color="tab:red", ls="--", label="plain GA (validation)")
        a.set(title=titles[key], xlabel="round")
        a.legend(fontsize=8)

    for m in METRICS:
        ax[0, 2].plot(rounds, [x.get(f"margin_{m}") for x in h], label=m)
    ax[0, 2].plot(rounds, [x.get("score") for x in h], "k-", lw=2, label="score (smallest)")
    for key, marker, label in [("validation_score", "ks", "validation score (all four)"),
                               ("validation_reward_score", "k*", "validation score (the reward's metrics)")]:
        val = [(x["round"], x[key]) for x in h if x.get(key) is not None]
        if val:
            ax[0, 2].plot(*zip(*val), marker, label=label)
    ax[0, 2].axhline(0, color="grey", lw=0.8)
    ax[0, 2].set(title="Margins over plain GA (> 0 = better)", xlabel="round")
    ax[0, 2].legend(fontsize=7)

    for key, label in [("kicks", "kicks"), ("wfm_sweeps", "WFM sweeps"), ("reverts", "reverts")]:
        ax[2, 0].plot(rounds, [x.get(key) for x in h], label=label)
    ax[2, 0].set(title="Interventions per episode", xlabel="round")
    ax[2, 0].legend(fontsize=8)

    ax[2, 1].plot(rounds, [x.get("final_step_scale") for x in h], label="step size at the end")
    ax[2, 1].plot(rounds, [x.get("focus_share") for x in h], label="share of decisions with focus")
    ax[2, 1].set(title="Settings", xlabel="round")
    ax[2, 1].legend(fontsize=8)

    for key in ("approx_kl", "clip_fraction", "explained_variance"):
        ax[2, 2].plot(rounds, [x.get(key) for x in h], label=key)
    ax[2, 2].set(title="PPO health", xlabel="round")
    ax[2, 2].legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def load_policy(path: Path, hidden: int, reward: str | None = None) -> tuple[ActorCritic, ObservationNorm, dict]:
    """A saved controller (policy_best.pt): the network, its observation scaling, and what else was saved.

    With `reward` other than its own, the network is rebuilt for that reward's observations: every
    observation both rewards share keeps its learned input weights and scaling, a new one enters with zero
    weight (and scaling 0 / 1), and one the new reward lacks is dropped. With zero weight on the new numbers
    the controller first plays exactly as it did; training then learns what they are worth.
    """
    saved = {**OLD_POLICY_DEFAULTS, **torch.load(path, weights_only=True)}
    old_names = list(saved["observation_names"])
    if len(old_names) != len(observation_names(saved["reward"])):
        raise ValueError(f"{path}: the controller sees {len(old_names)} numbers, its {saved['reward']} reward "
                         f"{len(observation_names(saved['reward']))}")
    old_model = ActorCritic(len(old_names), hidden, saved["beta_max"], saved["log2_beta"])
    old_model.load_state_dict(saved["model"])
    old_norm = ObservationNorm(len(old_names))
    old_norm.load_state_dict(saved["obs_norm"])
    if reward is None or reward == saved["reward"]:
        return old_model, old_norm, saved
    names = observation_names(reward)
    model, norm = ActorCritic(len(names), hidden, saved["beta_max"], saved["log2_beta"]), ObservationNorm(len(names))
    state = old_model.state_dict()
    for key in ("actor.0.weight", "critic.0.weight"):          # the two layers that read the observations
        weight = torch.zeros(state[key].shape[0], len(names))
        for j, name in enumerate(names):
            if name in old_names:
                weight[:, j] = state[key][:, old_names.index(name)]
        state[key] = weight
    model.load_state_dict(state)
    norm.count = old_norm.count
    for j, name in enumerate(names):
        if name in old_names:
            norm.mean[j], norm.var[j] = old_norm.mean[old_names.index(name)], old_norm.var[old_names.index(name)]
    return model, norm, {**saved, "reward": reward, "observation_names": names, "started_from_reward": saved["reward"]}


def run_name(args: dict) -> str:
    """What this run is, which is also where it goes: rl_<reward>_<N>modes_<M>masks, plus what makes
    it a different run from another with the same reward and size."""
    name = f"{RUN_NAME}_{args['reward']}_{args['n_modes']}modes_{args['planes']}masks"
    if args["beta_max"] != OLD_POLICY_DEFAULTS["beta_max"]:   # the controllers before 2026-12-03 have no suffix
        name += f"_beta-max{args['beta_max']:g}"
    if args.get("init_policy"):
        name += "_no_retraining" if args["rounds"] == 0 else "_fine_tuned"
    elif args["beta_start"] != OLD_POLICY_DEFAULTS["beta_start"]:
        name += f"_beta-start{args['beta_start']:g}"
    if args.get("seed"):
        name += f"_seed{args['seed']}"
    return name


def main() -> None:
    cli = parse_args()
    hidden = PPOConfig.hidden
    start_policy = None
    args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cli).items()}
    args["reward"] = args["reward"] or "crosstalk_keep_efficiency"
    args["test_seeds"] = cli.test_seeds or DEFAULT_TEST_SEEDS
    args["log2_beta"] = args["beta_max"] != OLD_POLICY_DEFAULTS["beta_max"]   # --beta-max 5 continues an old run
    args["beta_start"] = (tuned_beta(cli.out_root / "baselines" / f"{cli.n_modes}modes_{cli.planes}masks")
                          if cli.beta_start == "tuned" else float(cli.beta_start))
    if cli.init_policy:
        start_policy = load_policy(cli.init_policy, hidden, cli.reward)
        args.update({k: start_policy[2][k] for k in ("reward", "beta_max", "log2_beta")})
    folder = run_folder(cli.out_root, run_name(args))
    # The folder is named after the run, so finding a checkpoint there means this very run was
    # interrupted: continue it rather than start again on top of it.
    checkpoint_path = folder / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, weights_only=True) if checkpoint_path.exists() else None
    if checkpoint:
        saved = {**OLD_POLICY_DEFAULTS, **checkpoint["state"]["args"]}   # older runs saved fewer settings
        saved.pop("workers", None)       # runs from when episodes could be played on several GPUs
        differs = [k for k in ("n_px", "chunk", "iterations") if saved.get(k) != args[k]]
        if differs:
            raise SystemExit(f"{folder} holds a run with a different {', '.join(differs)}; "
                             f"use --out-root to put this one somewhere else")
        args = {**saved, "rounds": cli.rounds, "device": cli.device,
                "test_seeds": sorted(set(saved["test_seeds"]) | set(args["test_seeds"]))}
    log_path = folder / "run.log"
    torch.manual_seed(args["seed"])

    ppo_cfg = PPOConfig(episodes_per_round=args["episodes_per_round"])
    system = SystemConfig(n_px=args["n_px"], n_planes=args["planes"])
    env_cfg = EnvConfig(chunk_iterations=args["chunk"], budget_iterations=args["iterations"], reward=args["reward"])
    n_obs = len(observation_names(args["reward"]))
    model, norm = (start_policy[0], start_policy[1]) if start_policy else (
        ActorCritic(n_obs, hidden, args["beta_max"], args["log2_beta"], args["beta_start"]), ObservationNorm(n_obs))
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_cfg.learning_rate)
    state = {"args": args, "round": 0, "train_episodes": 0, "history": [], "validation_ga": None, "best_validation": None}
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        norm.load_state_dict(checkpoint["obs_norm"])
        state = {**state, **checkpoint["state"], "args": args}

    player = DesignPlayer(args, torch.device(args["device"]))
    curve = None
    if args["reward"] == CURVE_REWARD:
        # Tuned GA's curve, read once from the beta sweep at this size and kept, so a resumed run uses the same one.
        if not state.get("light_curve"):
            sweep = Path(args["out_root"]) / "baselines" / f"{args['n_modes']}modes_{args['planes']}masks"
            state["light_curve"] = asdict(light_curve(sweep))
        curve = LightCurve(**state["light_curve"])
        player.env.light_curve = curve
    run_info = {
        "started": now(), "finished": "", "phase": "", "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "host": platform.node(),
        "device": player.device_name, "torch": torch.__version__, "single_precision": args["single"],
        "reward": args["reward"], "N": args["n_modes"], "M": args["planes"],
        "beta_choice": f"{'log2 scale' if args['log2_beta'] else 'linear'}, 0 to {args['beta_max']:g}, "
                       + ("as the starting controller had it" if args.get("init_policy")
                          else f"an untrained controller plays {args['beta_start']:g}"),
        "init_policy": args.get("init_policy") or "", "policy_parameters": sum(p.numel() for p in model.parameters()),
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
            records = player.play([design_job("plain", s) for s in args["validation_seeds"]])
            state["validation_ga"] = {s: r["trace"] for s, r in zip(args["validation_seeds"], records)}
            save_checkpoint()
        ga_curve = GACurve.average(list(state["validation_ga"].values()))

        # 2. training
        while state["round"] < args["rounds"]:
            log(f"training round {state['round'] + 1} of {args['rounds']}")
            start = time.perf_counter()
            seeds = range(TRAIN_SEED_START + state["train_episodes"], TRAIN_SEED_START + state["train_episodes"] + args["episodes_per_round"])
            episodes = player.play([design_job("policy", s, deterministic=False, keep="decisions") for s in seeds], model, norm, ga_curve)
            for e in episodes:
                for s in e["steps"]:
                    norm.update(s["raw_obs"])   # after playing: every decision this round used the same scaling
            stats = ppo_update(model, optimizer, training_batch(episodes, ppo_cfg), ppo_cfg)
            state["train_episodes"] += len(episodes)
            state["round"] += 1

            validation = None
            if state["round"] % args["validate_every"] == 0 or state["round"] == args["rounds"]:
                records = player.play([design_job("policy", s) for s in args["validation_seeds"]], model, norm, ga_curve)
                per_problem = [margins(r["trace"], GACurve.from_trace(state["validation_ga"][s]))
                               for s, r in zip(args["validation_seeds"], records)]
                reward_metrics = REWARD_METRICS[args["reward"]]
                validation = {k: float(np.mean([r["final"][final] for r in records])) for k, final in VALIDATION_METRICS.items()}
                validation["score"] = float(np.mean([score(m) for m in per_problem]))
                if curve:   # how far below tuned GA's curve the final designs are
                    validation["reward_score"] = float(np.mean([curve.below(r["final"]["efficiency"], r["final"]["crosstalk"])
                                                                for r in records]))
                else:
                    validation["reward_score"] = (float(np.mean([score(m, reward_metrics) for m in per_problem]))
                                                  if reward_metrics else None)
                # What counts as best follows the reward: the lowest crosstalk, or the highest score over its own metrics.
                key = validation["reward_score"] if reward_metrics else -validation["crosstalk"]
                if state["best_validation"] is None or key > state["best_validation"]:
                    state["best_validation"] = key
                    torch.save({"model": model.state_dict(), "obs_norm": norm.state_dict(), "round": state["round"],
                                "observation_names": observation_names(args["reward"]), "reward": args["reward"],
                                **model.beta_settings()},
                               folder / "policy_best.pt")

            decisions = sum(len(e["settings"]["focus"]) for e in episodes)
            state["history"].append({
                "round": state["round"], "episodes": state["train_episodes"],
                "mean_return": float(np.mean([e["return"] for e in episodes])),
                **{f"mean_final_{k}": float(np.mean([e["final"][final] for e in episodes]))
                   for k, final in VALIDATION_METRICS.items()},
                **{(k if k == "score" else f"margin_{k}"): v for k, v in mean_margins(episodes, ga_curve).items()},
                **{key: float(np.mean([e["interventions"][p] for e in episodes]))
                   for key, p in [("kicks", "kick"), ("wfm_sweeps", "wfm_sweep"), ("reverts", "revert_to_best")]},
                "focus_share": sum(f >= 0 for e in episodes for f in e["settings"]["focus"]) / decisions,
                "final_step_scale": float(np.mean([e["settings"]["step_scale"][-1] for e in episodes])),
                **{k: stats[k] for k in ("entropy", "approx_kl", "clip_fraction", "explained_variance")},
                **{f"validation_{k}": validation and validation[k] for k in
                   [*VALIDATION_METRICS, "score", "reward_score"]},
                "minutes": (time.perf_counter() - start) / 60,
            })
            save_checkpoint()
            plot_training(state, folder / "training_curves.png")

        # 3. test: the best policy (or the latest, if none was validated) against plain GA and WFM
        best, best_norm, best_round = model, norm, state["round"]
        if (folder / "policy_best.pt").exists():
            best, best_norm, saved_policy = load_policy(folder / "policy_best.pt", hidden)
            best_round = saved_policy["round"]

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
            records = player.play([design_job(KINDS[m], s, keep="masks") for s, m in todo], best, best_norm, ga_curve)
            for (seed, method), record in zip(todo, records):
                record.pop("steps", None)
                if method == "rl":
                    record["policy_round"] = best_round
                torch.save(record, folder / f"test_{method}_seed{seed}.pt")
                test[seed][method] = record

        # 4. figures: the training curves, and the test analysed as for any finished run
        plot_training(state, folder / "training_curves.png")
        log("figures")
        analyse([folder], out=folder)
    finally:
        run_info["finished"] = now()
        log("finished" if all(len(test.get(s, {})) == len(METHODS) for s in args["test_seeds"]) else "stopped")


if __name__ == "__main__":
    main()
