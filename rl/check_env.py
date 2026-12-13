"""Acceptance check of the environment and the design methods, small enough for a laptop CPU (a few minutes):

  1. An episode where the controller changes nothing gives exactly the authors' GA:
     the same masks, the same trace and the same design cost.
  2. A GA schedule with the authors' values (the tuned-GA baseline's starting point) is that same GA.
  3. Every kind of action runs and gives a finite observation; beta reaches GA as asked, within the
     controller's own limit. A recorded path (knobs and interventions) replays to the same design.
  4. Every reward adds up over an episode to what it optimises, and each trace records every metric.
  5. Vanilla GD costs 2 x planes propagations per iteration and lowers the crosstalk.

    python -m rl.check_env

This is a check, not an experiment, so it prints PASS/FAIL and writes nothing.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from mplc.algorithms import GAConfig, run_ga
from mplc.gradient_descent import GDConfig, GDStepper, gd_propagations_per_iteration
from mplc.optics import MPLC, SystemConfig
from mplc.sorter import DATA_PATH, evaluate_padded, load_speckle_sorter, make_instance
from rl.designs import play_episode
from rl.env import CURVE_REWARD, PERTURBATIONS, REWARD_METRICS, Action, EnvConfig, GASchedule, MPLCEnv, RecordedSchedule
from rl.ga_comparison import GACurve, LightCurve, margins, score
from rl.ppo import ActorCritic

# A tiny problem: 6 modes on the stored 400 px bases, 3 planes. The chunks (25) do not line up
# with GA's evaluations (every 10) or with the episode length (60), on purpose.
N_MODES, N_PX, N_PLANES = 6, 400, 3
ITERATIONS, CHUNK = 60, 25
DEVICE, DTYPE = torch.device("cpu"), torch.complex64


def report(name: str, ok: bool) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return ok


def main() -> None:
    system = SystemConfig(n_px=N_PX, n_planes=N_PLANES)
    task = make_instance(load_speckle_sorter(DATA_PATH, N_MODES, N_PX, DEVICE, DTYPE), seed=1)
    ga_cfg = GAConfig(iterations=ITERATIONS, early_stop=False)

    # 1. The authors' GA, and the environment with "change nothing" actions, each on its own simulator.
    reference_mplc = MPLC(system, DEVICE, DTYPE)
    masks, history = run_ga(reference_mplc, task, ga_cfg)

    env = MPLCEnv(MPLC(system, DEVICE, DTYPE), EnvConfig(chunk_iterations=CHUNK, budget_iterations=ITERATIONS, ga=ga_cfg))
    env.reset(task)
    done, steps = False, 0
    while not done:
        _, _, done, info = env.step(Action())
        steps += 1

    results = [
        report(f"episode has {steps} steps (expected 3: 25 + 25 + 10 iterations)", steps == 3),
        report("masks identical to the authors' GA", torch.equal(masks, env.ga.masks)),
        report("crosstalk trace identical", history.crosstalk == env.ga.history.crosstalk),
        report("design cost identical", history.propagations_total == info["propagations"]),
        report("the episode used exactly the budget (plain GA's cost)", info["propagations"] == env.budget),
    ]

    # 2. The authors' values as a fixed schedule.
    record = play_episode(env, task, schedule=GASchedule())
    results.append(report("schedule with the authors' values: masks identical to the authors' GA",
                          torch.equal(masks, record["masks"].to(masks.dtype))))

    # 3. Every kind of action, once each, on a short episode.
    actions = [Action(step_change=2.0, beta=3.0, gamma=0.1, focus=1.5)] + [Action(perturbation=p) for p in PERTURBATIONS]
    env.reset(task)
    for action in actions:
        if env.iterations_left() == 0:
            env.reset(task)
        observation, reward, _, _ = env.step(action)
        results.append(report(f"action {action} gives a finite observation and reward",
                              bool(np.isfinite(observation).all()) and np.isfinite(reward)))

    # 3b. Beta: the environment passes any beta >= 0 to GA (until 2026-12-03 it cut it at 5, which turned
    #     tuned GA's beta 8 into 5); the controller's own limit is applied by the controller.
    env.reset(task)
    env.step(Action(beta=32.0))
    results.append(report("a schedule's beta 32 reaches GA unchanged", env.ga.settings.beta == 32.0))
    numbers = (torch.tensor([0.0, 3.0, 0.0, 1.0]), torch.tensor(0), torch.tensor(0))   # second number: log2 beta, or beta
    new, old = ActorCritic(4, 8), ActorCritic(4, 8, beta_max=5.0, log2_beta=False)
    results.append(report("a new controller's 3 means beta 2**3 = 8; an old one's 3 means beta 3; 7 is cut to 5",
                          new.to_action(*numbers).beta == 8.0 and old.to_action(*numbers).beta == 3.0
                          and old.to_action(torch.tensor([0.0, 7.0, 0.0, 1.0]), *numbers[1:]).beta == 5.0))
    for start, model in [(2.0, new), (8.0, ActorCritic(4, 8, beta_start=8.0))]:
        plays = model.to_action(model.act(np.zeros(4, dtype=np.float32), deterministic=True)["continuous"], *numbers[1:]).beta
        results.append(report(f"an untrained controller with beta_start {start:g} plays beta {plays:.3f}",
                              abs(plays / start - 1) < 0.05))

    # 3b. The ablation's replay: a design's recorded path (knobs and interventions), replayed whole,
    #     gives that design back exactly; without its interventions it is a different design.
    path = RecordedSchedule(step_scale=(1.5, 0.8, 1.0), beta=(1.0, 3.0, 2.5), gamma=(0.0, 0.1, 0.0),
                            perturbation=("none", "wfm_sweep", "none"))
    played = play_episode(env, task, schedule=path)
    s = played["settings"]
    replay = RecordedSchedule(tuple(s["step_scale"]), tuple(s["beta"]), tuple(s["gamma"]),
                              perturbation=tuple(s["perturbation"]))
    replayed = play_episode(env, task, schedule=replay)
    no_sweeps = play_episode(env, task, schedule=replace(replay, knobs=("step", "beta", "gamma")))
    results.append(report(f"a recorded path with a WFM sweep replays to the same masks ({played['interventions']})",
                          played["interventions"]["wfm_sweep"] == 1 and torch.equal(played["masks"], replayed["masks"])))
    results.append(report("the same path without its interventions is another design",
                          no_sweeps["interventions"]["wfm_sweep"] == 0 and not torch.equal(played["masks"], no_sweeps["masks"])))

    # 4. The rewards: each episode's rewards add up to the quantity that reward optimises, and the
    #    trace records every metric at every pause.
    plain = play_episode(env, task)
    ga_curve = GACurve.from_trace(plain["trace"])
    results.append(report("the trace records crosstalk, efficiency, the worst mode and fidelity at every pause",
                          all(len(plain["trace"][k]) == len(plain["trace"]["propagations"])
                              for k in ("crosstalk", "efficiency", "worst_crosstalk", "fidelity"))))
    results.append(report(f"the measuring cost is recorded ({plain['padded_evaluations']} measurements)",
                          plain["padded_evaluations"] == len(plain["trace"]["propagations"])))
    schedule = GASchedule(beta=3.0)   # not plain GA and not a point of the curve below, so no margin is trivially 0
    schedule_trace = play_episode(env, task, schedule=schedule)["trace"]
    # Tuned GA's curve from constant-beta designs of this problem, for the below_curve reward.
    curve_finals = {beta: [play_episode(env, task, schedule=GASchedule(beta=beta))["final"]] for beta in (1.0, 2.0, 4.0)}
    light_curve = LightCurve.from_designs(curve_finals)
    on_curve = [light_curve.below(f[0]["efficiency"], f[0]["crosstalk"]) for f in curve_finals.values()]
    results.append(report(f"tuned GA's own designs lie on its curve ({max(map(abs, on_curve)):.1e})",
                          max(map(abs, on_curve)) < 1e-9))
    for reward, metrics in REWARD_METRICS.items():
        reward_env = MPLCEnv(MPLC(system, DEVICE, DTYPE),
                             EnvConfig(chunk_iterations=CHUNK, budget_iterations=ITERATIONS, ga=ga_cfg, reward=reward))
        reward_env.ga_curve, reward_env.light_curve = ga_curve, light_curve
        reward_env.reset(task)
        start = light_curve.below(reward_env.metrics.efficiency, reward_env.metrics.crosstalk)
        total, done = 0.0, False
        while not done:
            _, step_reward, done, _ = reward_env.step(schedule.action(reward_env))
            total += step_reward
        if reward == CURVE_REWARD:
            final = reward_env.metrics
            expected = light_curve.below(final.efficiency, final.crosstalk) - start
            name = f"reward {reward}: the episode's rewards add up to the final margin below tuned GA's curve, minus the start's"
        elif metrics:
            expected = score(margins(schedule_trace, ga_curve), metrics)
            name = f"reward {reward}: the episode's rewards add up to the score over {', '.join(metrics)}"
        else:
            expected = float(np.log(schedule_trace["crosstalk"][0] / schedule_trace["crosstalk"][-1]))
            name = f"reward {reward}: the episode's rewards add up to ln(start / final crosstalk)"
        results.append(report(f"{name} ({total:+.4f} vs {expected:+.4f})", abs(total - expected) < 1e-6))
        results.append(report(f"reward {reward}: the controller sees {len(reward_env.observation_names)} numbers",
                              len(reward_env.observation_names) == 24 + len(metrics)))

    # 5. Vanilla GD.
    gd_mplc = MPLC(system, DEVICE, DTYPE)
    gd = GDStepper(gd_mplc, task, GDConfig())
    cost_before = gd.propagations
    gd.run(40)
    cost = gd.propagations - cost_before
    with gd_mplc.uncounted():
        start = evaluate_padded(gd_mplc, gd_mplc.zero_masks(), task).crosstalk
        end = evaluate_padded(gd_mplc, gd.masks, task).crosstalk
    results.append(report(f"vanilla GD costs {gd_propagations_per_iteration(N_PLANES)} propagations per iteration",
                          cost == 40 * gd_propagations_per_iteration(N_PLANES)))
    results.append(report(f"vanilla GD lowers the crosstalk ({100 * start:.1f}% -> {100 * end:.1f}% in 40 iterations)", end < 0.5 * start))

    print("ALL PASSED" if all(results) else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
