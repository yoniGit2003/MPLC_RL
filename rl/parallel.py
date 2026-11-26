"""Play design episodes on several devices at once (e.g. the two GPUs of srvr-3).

One worker process per device. Each worker builds its own simulator and environment on its device
and loads the problem data once; then it plays the jobs it is sent, with the policy weights it is
sent, and returns the records. The learning itself (rl/ppo.py) stays in the main process, so the
algorithm is the same as with one device; only the playing is split up.

A job is one design:
  {"kind": "plain" | "policy" | "wfm", "seed": problem seed, "deterministic": bool, "keep": what to keep}
  plain    the authors' GA through the environment (Action() at every decision)
  policy   the controller; sampled actions while training, deterministic for validation and test
  wfm      wavefront matching, 1000 iterations as in Stage A
"""
from __future__ import annotations

import traceback
from pathlib import Path

import torch
import torch.multiprocessing as mp

from mplc.algorithms import WFMConfig, run_wfm
from mplc.optics import MPLC, SystemConfig
from mplc.sorter import SorterTask, evaluate_padded, load_speckle_sorter, make_instance

from .env import EnvConfig, MPLCEnv
from .ppo import ActorCritic, ObservationNorm, play_episode


def problem(base: SorterTask, seed: int) -> SorterTask:
    """Seed 0 is the authors' original set of modes; other seeds mix it (make_instance)."""
    return base if seed == 0 else make_instance(base, seed)


def build_env(setup: dict, device: torch.device) -> tuple[MPLCEnv, SorterTask]:
    """The environment and the problem data for one device. `setup` holds the run's settings."""
    dtype = torch.complex64 if setup["single"] else torch.complex128
    system = SystemConfig(n_px=setup["n_px"], n_planes=setup["planes"])
    env_cfg = EnvConfig(chunk_iterations=setup["chunk"], budget_iterations=setup["iterations"], reward=setup["reward"])
    env = MPLCEnv(MPLC(system, device, dtype), env_cfg)
    base = load_speckle_sorter(Path(setup["data"]), setup["n_modes"], setup["n_px"], device, dtype)
    return env, base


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


def run_job(env: MPLCEnv, base: SorterTask, job: dict, model: ActorCritic, norm: ObservationNorm) -> dict:
    task = problem(base, job["seed"])
    if job["kind"] == "wfm":
        return run_wfm_design(env, task)
    policy = model if job["kind"] == "policy" else None
    record = play_episode(env, task, policy, norm, deterministic=job["deterministic"], keep_decisions=job["keep"] == "decisions")
    if job["keep"] != "masks":
        record.pop("masks")
    # Plain numbers instead of many small tensors: cheaper to send between processes.
    record["steps"] = [{k: (v.numpy() if torch.is_tensor(v) else v) for k, v in s.items()} for s in record["steps"]]
    return record


def _worker(device: str, setup: dict, inbox: mp.Queue, outbox: mp.Queue) -> None:
    try:
        env, base = build_env(setup, torch.device(device))
        model = ActorCritic(len(env.observation_names), setup["hidden"])
        norm = ObservationNorm(len(env.observation_names))
        outbox.put(("ready", torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu"))
        while (message := inbox.get()) is not None:
            model.load_state_dict(message["model"])
            norm.load_state_dict(message["norm"])
            env.ga_curve = message["ga_curve"]
            for index, job in message["jobs"]:
                outbox.put(("result", (index, run_job(env, base, job, model, norm))))
    except Exception:
        outbox.put(("error", traceback.format_exc()))


class EpisodePlayers:
    """Worker processes, one per device. `play(jobs, ...)` returns the records in the order of `jobs`."""

    def __init__(self, devices: list[str], setup: dict):
        context = mp.get_context("spawn")   # CUDA cannot be used in forked processes
        self.outbox = context.Queue()
        self.inboxes = [context.Queue() for _ in devices]
        self.processes = [context.Process(target=_worker, args=(d, setup, q, self.outbox), daemon=True)
                          for d, q in zip(devices, self.inboxes)]
        for p in self.processes:
            p.start()
        self.device_names = [self._receive("ready") for _ in devices]

    def play(self, jobs: list[dict], model: ActorCritic, norm: ObservationNorm, ga_curve) -> list[dict]:
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        n = len(self.inboxes)
        for w, inbox in enumerate(self.inboxes):
            share = [(i, job) for i, job in enumerate(jobs) if i % n == w]
            if share:
                inbox.put({"model": weights, "norm": norm.state_dict(), "ga_curve": ga_curve, "jobs": share})
        records = [None] * len(jobs)
        for _ in jobs:
            index, record = self._receive("result")
            records[index] = record
        return records

    def close(self) -> None:
        for inbox in self.inboxes:
            inbox.put(None)
        for p in self.processes:
            p.join(timeout=30)

    def _receive(self, expected: str):
        kind, payload = self.outbox.get()
        if kind == "error":
            raise RuntimeError(f"an episode worker failed:\n{payload}")
        assert kind == expected, f"expected {expected!r} from a worker, got {kind!r}"
        return payload
