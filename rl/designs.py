"""Playing whole designs: one design = one problem designed from flat masks until the budget is spent.

The design methods compared in this project, all on the same problems and (except WFM) with the same
design budget, plain GA's cost for `iterations` iterations:
  wfm       wavefront matching, 1000 iterations as in Stage A (its propagations are its own cost)
  gd        vanilla gradient descent with Adam (mplc/gradient_descent.py)
  plain     the authors' GA through the environment: Action() at every decision
  schedule  GA with constant knobs (GASchedule): tuned GA, one point of its dial
  replay    GA replaying a controller's recorded knob path (RecordedSchedule), with only some knobs
            switched on: the ablation that asks which knob did the work
  policy    GA steered by the RL controller; sampled actions while training, deterministic otherwise

`play_episode` plays one GA design through the environment and records it; `DesignPlayer` builds the
simulator and the problem data once on a device and plays lists of jobs:
    {"kind": one of KINDS, "seed": problem seed, "deterministic": bool,
     "keep": "decisions" (what PPO needs) | "masks" (test designs) | "trace" (only the metrics),
     "schedule": GASchedule or RecordedSchedule fields (kinds "schedule", "replay"), "gd": GDConfig fields (kind "gd")}
A record holds the trace (padded metrics at every pause, against design cost; GA and GD pause every
chunk of the budget, i.e. at the same design costs), the final metrics, the interventions, the settings
chosen (GA kinds) and optionally the decisions and the masks. WFM's trace is unpadded (every 10 iterations).
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from mplc.algorithms import WFMConfig, run_wfm
from mplc.gradient_descent import GDConfig, GDStepper, gd_propagations_per_iteration
from mplc.optics import MPLC, SystemConfig
from mplc.sorter import SorterMetrics, SorterTask, evaluate_padded, load_speckle_sorter, problem

from .env import PERTURBATIONS, Action, EnvConfig, GASchedule, MPLCEnv, RecordedSchedule
from .ga_comparison import GACurve
from .ppo import ActorCritic, ObservationNorm

KINDS = ("wfm", "gd", "plain", "schedule", "replay", "policy")


def design_job(kind: str, seed: int, deterministic: bool = True, keep: str = "trace",
               schedule: GASchedule | RecordedSchedule | None = None, gd: GDConfig | None = None) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    job = {"kind": kind, "seed": seed, "deterministic": deterministic, "keep": keep}
    if schedule is not None:
        job["schedule"] = asdict(schedule)
    if gd is not None:
        job["gd"] = asdict(gd)
    return job


def final_metrics(m: SorterMetrics) -> dict:
    return {"crosstalk": m.crosstalk, "efficiency": m.efficiency, "loc_fidelity": m.loc_fidelity,
            "worst_crosstalk": m.crosstalk_per_mode.max().item(),
            "crosstalk_per_mode": m.crosstalk_per_mode, "efficiency_per_mode": m.efficiency_per_mode}


def play_episode(env: MPLCEnv, task: SorterTask, model: ActorCritic | None = None, norm: ObservationNorm | None = None,
                 deterministic: bool = False, keep_decisions: bool = False,
                 schedule: GASchedule | RecordedSchedule | None = None) -> dict:
    """One design of `task`: by `model` if given, else by `schedule` if given, else plain GA.

    keep_decisions=True keeps what PPO needs for every decision (observation raw and scaled, action,
    log-probability, value, reward). The observation scaling is not changed here.
    """
    raw = env.reset(task)
    trace = {"propagations": [env.ga.propagations], "crosstalk": [env.metrics.crosstalk],
             "efficiency": [env.metrics.efficiency], "worst_crosstalk": [env.metrics.crosstalk_per_mode.max().item()],
             "fidelity": [env.metrics.loc_fidelity]}
    settings = {"budget_used": [], "step_scale": [], "beta": [], "gamma": [], "focus": [], "perturbation": []}
    steps = []
    done = False
    while not done:
        decision = None
        if model is not None:
            obs = norm(raw)
            decision = model.act(obs, deterministic)
            action = model.to_action(decision["continuous"], decision["weighting"], decision["intervention"])
        elif schedule is not None:
            action = schedule.action(env)
        else:
            action = Action()

        budget_used = env.ga.propagations / env.budget
        raw_before = raw
        raw, reward, done, info = env.step(action)

        if keep_decisions:
            steps.append({"raw_obs": raw_before, "obs": obs, "reward": reward, **decision})
        s = env.ga.settings
        settings["budget_used"].append(budget_used)
        settings["step_scale"].append(s.step_scale)
        settings["beta"].append(s.beta)
        settings["gamma"].append(s.gamma)
        settings["focus"].append(-1.0 if s.focus is None else s.focus)
        settings["perturbation"].append(action.perturbation)
        trace["propagations"].append(info["propagations"])
        trace["crosstalk"].append(env.metrics.crosstalk)
        trace["efficiency"].append(env.metrics.efficiency)
        trace["worst_crosstalk"].append(env.metrics.crosstalk_per_mode.max().item())
        trace["fidelity"].append(env.metrics.loc_fidelity)

    return {
        "steps": steps,
        "trace": trace,
        "settings": settings,
        "final": final_metrics(env.metrics),
        "return": sum(s["reward"] for s in steps) if keep_decisions else None,
        "interventions": {p: settings["perturbation"].count(p) for p in PERTURBATIONS[1:]},
        "propagations": info["propagations"],
        "padded_evaluations": info["padded_evaluations"],   # the measuring cost, not charged to the budget
        "iterations": info["iteration"],
        "masks": env.ga.masks.float().cpu(),
    }


class DesignPlayer:
    """Plays designs on one device; the simulator, the environment and the problem data are built once.

    `setup` holds the run's settings: data, n_modes, planes, n_px, iterations, chunk, reward, single.
    """

    def __init__(self, setup: dict, device: torch.device):
        dtype = torch.complex64 if setup["single"] else torch.complex128
        system = SystemConfig(n_px=setup["n_px"], n_planes=setup["planes"])
        env_cfg = EnvConfig(chunk_iterations=setup["chunk"], budget_iterations=setup["iterations"], reward=setup["reward"])
        self.env = MPLCEnv(MPLC(system, device, dtype), env_cfg)
        self.base = load_speckle_sorter(Path(setup["data"]), setup["n_modes"], setup["n_px"], device, dtype)
        self.device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    def play(self, jobs: list[dict], model: ActorCritic | None = None, norm: ObservationNorm | None = None,
             ga_curve: GACurve | None = None) -> list[dict]:
        """The records of `jobs`, in order. `ga_curve` (plain GA's metrics) is needed by the rewards made of
        margins over plain GA (crosstalk_keep_efficiency, beat_ga)."""
        self.env.ga_curve = ga_curve
        return [self._play(job, model, norm) for job in jobs]

    def _play(self, job: dict, model: ActorCritic | None, norm: ObservationNorm | None) -> dict:
        task = problem(self.base, job["seed"])
        if job["kind"] == "wfm":
            return self._wfm(task)
        if job["kind"] == "gd":
            record = self._gd(task, GDConfig(**job.get("gd", {})))
            if job["keep"] != "masks":
                record.pop("masks")
            return record
        record = play_episode(self.env, task,
                              model=model if job["kind"] == "policy" else None, norm=norm,
                              deterministic=job["deterministic"], keep_decisions=job["keep"] == "decisions",
                              schedule=self._schedule(job))
        if job["keep"] != "masks":
            record.pop("masks")
        return record

    @staticmethod
    def _schedule(job: dict) -> GASchedule | RecordedSchedule | None:
        """The fixed rule this job plays GA with, if any."""
        if job["kind"] == "schedule":
            return GASchedule(**job["schedule"])
        if job["kind"] == "replay":
            fields = {k: tuple(v) for k, v in job["schedule"].items()}
            return RecordedSchedule(**fields)
        return None

    def _gd(self, task: SorterTask, cfg: GDConfig) -> dict:
        """Vanilla GD on the same budget as GA, measured (padded) at the same design costs as GA's pauses."""
        env, mplc = self.env, self.env.mplc
        cost = gd_propagations_per_iteration(mplc.n_planes)
        per_pause = max(1, env.cfg.chunk_iterations * env.cost_per_iteration // cost)   # 75 iterations at 5 planes
        gd = GDStepper(mplc, task, cfg)
        trace = {k: [] for k in ("propagations", "crosstalk", "efficiency", "worst_crosstalk", "fidelity")}

        def measure() -> SorterMetrics:
            with mplc.uncounted():
                m = evaluate_padded(mplc, gd.masks, task)
            for key, value in [("propagations", gd.propagations), ("crosstalk", m.crosstalk),
                               ("efficiency", m.efficiency), ("worst_crosstalk", m.crosstalk_per_mode.max().item()),
                               ("fidelity", m.loc_fidelity)]:
                trace[key].append(value)
            return m

        final = measure()
        while (left := (env.budget - gd.propagations) // cost) > 0:
            gd.run(min(per_pause, left))
            final = measure()
        return {"trace": trace, "final": final_metrics(final), "interventions": {}, "config": asdict(cfg),
                "propagations": gd.propagations, "padded_evaluations": len(trace["propagations"]),
                "iterations": gd.iteration, "masks": gd.masks.float().cpu()}

    def _wfm(self, task: SorterTask) -> dict:
        mplc = self.env.mplc
        masks, history = run_wfm(mplc, task, WFMConfig(iterations=1000))
        with mplc.uncounted():
            final = evaluate_padded(mplc, masks, task)
        return {
            "final": final_metrics(final),
            "trace": {"propagations": history.propagations, "crosstalk": history.crosstalk},   # unpadded, every 10 iterations
            "interventions": {},
            "propagations": history.propagations_total,
            "masks": masks.float().cpu(),
        }
