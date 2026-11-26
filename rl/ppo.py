"""The RL controller: a small actor-critic network trained with PPO (Schulman et al., 2017).

  actor   observation -> a probability distribution over actions (the policy)
  critic  observation -> V, the sum of rewards still expected from here (see the rewards in rl/env.py)

Training repeats rounds of:
  1. play episodes with the current policy; it samples its actions, so it explores,
  2. for every decision, compute the advantage: how much better things went than the critic
     expected (GAE, Schulman et al., 2016),
  3. update both networks for a few passes over these decisions with PPO's clipped objective:
     make actions with a positive advantage more likely and the others less likely, but never
     change the probability of an action by more than `clip` (20%) per round, so data played by
     the old policy stays valid for the update.

The action has five parts (see rl/env.py):
  continuous (Gaussian):  log2 of the step change, beta, gamma, focus strength
  discrete:               mode weighting (the authors' rule or focus), intervention (none, kick, WFM sweep, revert)
The network starts at "change nothing" (= plain GA) with a little randomness around it, so
learning starts from the authors' algorithm and explores near it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from mplc.sorter import SorterTask

from .env import PERTURBATIONS, Action, MPLCEnv

# Continuous action parts: (name, "change nothing" value, starting spread of the exploration).
CONTINUOUS = [
    ("log2_step_change", 0.0, 0.15),   # 0 keeps the step; +1 doubles it, -1 halves it
    ("beta", 2.0, 0.3),                # the authors' crosstalk penalty
    ("gamma", 0.0, 0.05),              # the authors' background weight
    ("focus_strength", 1.0, 0.5),      # used only when the mode weighting is "focus"
]
WEIGHTINGS = ("authors", "focus")
# Starting log-odds of the discrete parts: changing nothing is much more likely than the rest.
WEIGHTING_BIAS = (2.0, 0.0)                 # P(authors' rule) = 0.88
INTERVENTION_BIAS = (4.0, 0.0, 0.0, 0.0)    # P(none) = 0.95; each intervention 0.017 per decision


@dataclass
class PPOConfig:
    episodes_per_round: int = 8        # episodes played between two updates (8 x 60 = 480 decisions)
    epochs: int = 10                   # passes over those decisions per update
    minibatch_size: int = 60
    learning_rate: float = 3e-4
    discount: float = 1.0              # the episode return is then exactly ln(start / final crosstalk)
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01         # keeps some randomness, so the policy keeps trying things
    max_grad_norm: float = 0.5
    target_kl: float = 0.03            # stop the passes early if the policy moved too far
    hidden: int = 128                  # units per hidden layer


class ActorCritic(nn.Module):
    def __init__(self, n_observations: int, hidden: int):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(n_observations, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.mean = nn.Linear(hidden, len(CONTINUOUS))
        self.log_std = nn.Parameter(torch.tensor([math.log(spread) for _, _, spread in CONTINUOUS]))
        self.weighting = nn.Linear(hidden, len(WEIGHTINGS))
        self.intervention = nn.Linear(hidden, len(PERTURBATIONS))
        self.critic = nn.Sequential(nn.Linear(n_observations, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))

        # Start at "change nothing": tiny weights, so every head outputs about its bias.
        starts = [(self.mean, [value for _, value, _ in CONTINUOUS]), (self.weighting, WEIGHTING_BIAS),
                  (self.intervention, INTERVENTION_BIAS)]
        for head, bias in starts:
            nn.init.normal_(head.weight, std=0.01)
            head.bias.data = torch.tensor(bias, dtype=torch.float32)

    def distributions(self, obs: torch.Tensor) -> tuple[Normal, Categorical, Categorical]:
        h = self.actor(obs)
        return Normal(self.mean(h), self.log_std.exp()), Categorical(logits=self.weighting(h)), Categorical(logits=self.intervention(h))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def log_prob_and_entropy(self, obs, continuous, weighting, intervention) -> tuple[torch.Tensor, torch.Tensor]:
        """log pi(action | obs) of the whole action (the parts are independent, so their logs add up), and its entropy."""
        cont, weight, inter = self.distributions(obs)
        log_prob = cont.log_prob(continuous).sum(-1) + weight.log_prob(weighting) + inter.log_prob(intervention)
        entropy = cont.entropy().sum(-1) + weight.entropy() + inter.entropy()
        return log_prob, entropy

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> dict:
        """Pick an action: sampled while training, the most likely one when `deterministic`."""
        x = torch.as_tensor(obs)
        cont, weight, inter = self.distributions(x)
        if deterministic:
            c, w, i = cont.mean, weight.probs.argmax(), inter.probs.argmax()
        else:
            c, w, i = cont.sample(), weight.sample(), inter.sample()
        log_prob = cont.log_prob(c).sum() + weight.log_prob(w) + inter.log_prob(i)
        return {"continuous": c, "weighting": w, "intervention": i, "log_prob": log_prob, "value": self.value(x)}


def to_env_action(continuous: torch.Tensor, weighting: torch.Tensor, intervention: torch.Tensor) -> Action:
    """The network's numbers as an environment Action (the environment clips them to the allowed ranges)."""
    log2_step, beta, gamma, focus = continuous.tolist()
    return Action(step_change=2.0 ** log2_step, beta=beta, gamma=gamma,
                  focus=None if WEIGHTINGS[int(weighting)] == "authors" else focus,
                  perturbation=PERTURBATIONS[int(intervention)])


class ObservationNorm:
    """Running mean and spread of each observation number; the network sees (x - mean) / spread.

    The raw numbers live on very different scales (e.g. a crosstalk change of 1e-4 next to a step
    count of 10), which a network handles badly.
    """

    def __init__(self, n: int):
        self.count, self.mean, self.var = 1e-4, np.zeros(n), np.ones(n)

    def update(self, x: np.ndarray) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean = self.mean + delta / self.count
        self.var = self.var + (delta * (x - self.mean) - self.var) / self.count

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    def state_dict(self) -> dict:
        return {"count": self.count, "mean": torch.tensor(self.mean), "var": torch.tensor(self.var)}

    def load_state_dict(self, d: dict) -> None:
        self.count, self.mean, self.var = d["count"], d["mean"].numpy(), d["var"].numpy()


# ---------------------------------------------------------------- playing

def play_episode(env: MPLCEnv, task: SorterTask, model: ActorCritic | None = None, norm: ObservationNorm | None = None,
                 deterministic: bool = False, keep_decisions: bool = False) -> dict:
    """One design of `task`. With model=None it is plain GA (Action() at every decision).

    keep_decisions=True keeps what PPO needs for every decision (observation raw and scaled, action,
    log-probability, value, reward). The observation scaling is not changed here.
    Returns the per-pause trace (padded metrics), the settings chosen, and the final result.
    """
    raw = env.reset(task)
    worst = env.metrics.crosstalk_per_mode.max().item()
    trace = {"propagations": [env.ga.propagations], "crosstalk": [env.metrics.crosstalk],
             "efficiency": [env.metrics.efficiency], "worst_crosstalk": [worst]}
    settings = {"budget_used": [], "step_scale": [], "beta": [], "gamma": [], "focus": [], "perturbation": []}
    steps = []
    done = False
    while not done:
        decision = None
        if model is None:
            action = Action()
        else:
            obs = norm(raw)
            decision = model.act(obs, deterministic)
            action = to_env_action(decision["continuous"], decision["weighting"], decision["intervention"])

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

    final = env.metrics
    return {
        "steps": steps,
        "trace": trace,
        "settings": settings,
        "final": {
            "crosstalk": final.crosstalk, "efficiency": final.efficiency, "loc_fidelity": final.loc_fidelity,
            "worst_crosstalk": final.crosstalk_per_mode.max().item(),
            "crosstalk_per_mode": final.crosstalk_per_mode, "efficiency_per_mode": final.efficiency_per_mode,
        },
        "return": sum(s["reward"] for s in steps) if keep_decisions else None,
        "interventions": {p: settings["perturbation"].count(p) for p in PERTURBATIONS[1:]},
        "propagations": info["propagations"],
        "iterations": info["iteration"],
        "masks": env.ga.masks.float().cpu(),
    }


# ---------------------------------------------------------------- learning

def training_batch(episodes: list[dict], cfg: PPOConfig) -> dict[str, torch.Tensor]:
    """All decisions of the episodes, with their advantages (GAE) and the returns the critic should predict."""
    columns = {k: [] for k in ("obs", "continuous", "weighting", "intervention", "log_prob", "value", "advantage", "return")}
    for episode in episodes:
        steps = episode["steps"]
        rewards = np.array([s["reward"] for s in steps])
        values = np.array([float(s["value"]) for s in steps])
        advantages = np.zeros_like(rewards)
        running = 0.0
        for t in reversed(range(len(steps))):
            next_value = values[t + 1] if t + 1 < len(steps) else 0.0   # nothing follows the last decision
            delta = rewards[t] + cfg.discount * next_value - values[t]  # one-step surprise
            running = delta + cfg.discount * cfg.gae_lambda * running
            advantages[t] = running
        for t, s in enumerate(steps):
            for k in ("obs", "continuous", "weighting", "intervention", "log_prob"):
                columns[k].append(np.asarray(s[k]))
            columns["value"].append(float(values[t]))
            columns["advantage"].append(float(advantages[t]))
            columns["return"].append(float(advantages[t] + values[t]))
    batch = {k: torch.as_tensor(np.stack(columns[k])) for k in ("obs", "continuous", "weighting", "intervention", "log_prob")}
    batch.update({k: torch.tensor(columns[k], dtype=torch.float32) for k in ("value", "advantage", "return")})
    return batch


def ppo_update(model: ActorCritic, optimizer: torch.optim.Optimizer, batch: dict, cfg: PPOConfig) -> dict[str, float]:
    """A few passes of PPO's clipped objective over `batch`. Returns how the update went."""
    n = len(batch["obs"])
    advantages = (batch["advantage"] - batch["advantage"].mean()) / (batch["advantage"].std() + 1e-8)
    log = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_fraction": []}
    epochs_done = 0
    for _ in range(cfg.epochs):
        epoch_kl = []
        for idx in torch.randperm(n).split(cfg.minibatch_size):
            log_prob, entropy = model.log_prob_and_entropy(batch["obs"][idx], batch["continuous"][idx],
                                                           batch["weighting"][idx], batch["intervention"][idx])
            log_ratio = log_prob - batch["log_prob"][idx]
            ratio = log_ratio.exp()                                       # pi_new / pi_old for each decision
            a = advantages[idx]
            policy_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            value_loss = (model.value(batch["obs"][idx]) - batch["return"][idx]).pow(2).mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean().item()             # estimate of KL(old || new)
                epoch_kl.append(kl)
                log["policy_loss"].append(policy_loss.item())
                log["value_loss"].append(value_loss.item())
                log["entropy"].append(entropy.mean().item())
                log["approx_kl"].append(kl)
                log["clip_fraction"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
        epochs_done += 1
        if np.mean(epoch_kl) > cfg.target_kl:
            break

    with torch.no_grad():
        predicted = model.value(batch["obs"])
        explained = 1 - (batch["return"] - predicted).var() / (batch["return"].var() + 1e-12)
    stats = {k: float(np.mean(v)) for k, v in log.items()}
    stats.update({"explained_variance": explained.item(), "epochs": epochs_done})
    return stats
