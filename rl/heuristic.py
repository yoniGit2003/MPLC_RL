"""A hand-written controller for the GA environment (Stage B2): fixed rules, no learning.

It is the baseline the learned controller must beat (criterion C2). Two rules, from the plan:

  1. Annealing: when progress stalls, halve the step size, so GA fine-tunes with smaller moves.
  2. Kick on plateau: when progress stalls and the step is already small, kick the most stuck
     plane. If the next chunk ends worse than the best so far, go back to the best masks.

"Progress stalls" = for `patience` chunks in a row, the padded crosstalk dropped by less than
`min_improvement` (relative) per chunk.

    controller = HeuristicController()
    observation = env.reset(task); controller.reset()
    while not done:
        observation, reward, done, info = env.step(controller.act(env.observation_dict()))
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .env import Action


@dataclass
class HeuristicConfig:
    patience: int = 3                  # stalled chunks in a row before acting
    min_improvement: float = 0.01      # a chunk counts as progress if crosstalk dropped by at least 1%
    step_shrink: float = 0.5           # annealing: step size is multiplied by this on a plateau
    min_step_scale: float = 1 / 8      # below this the step is not shrunk further; kick instead


class HeuristicController:
    def __init__(self, cfg: HeuristicConfig | None = None):
        self.cfg = cfg or HeuristicConfig()
        self.reset()

    def reset(self) -> None:
        """Call at the start of every episode."""
        self.stalled_chunks = 0
        self.best_crosstalk = math.inf
        self.just_kicked = False
        self.decisions = {"nothing": 0, "shrink_step": 0, "kick": 0, "revert_to_best": 0}

    def act(self, observation: dict[str, float]) -> Action:
        """Pick the action for the next chunk from the environment's named observation."""
        crosstalk = observation["crosstalk"]
        before = crosstalk - observation["crosstalk_change"]
        progressed = observation["crosstalk_change"] <= -self.cfg.min_improvement * before
        self.stalled_chunks = 0 if progressed else self.stalled_chunks + 1

        kick_failed = self.just_kicked and crosstalk > self.best_crosstalk
        self.best_crosstalk = min(self.best_crosstalk, crosstalk)
        self.just_kicked = False

        if kick_failed:
            return self._decide("revert_to_best", Action(perturbation="revert_to_best"))

        if self.stalled_chunks >= self.cfg.patience:
            self.stalled_chunks = 0
            step_scale = 2 ** observation["log2_step_scale"]
            if step_scale * self.cfg.step_shrink >= self.cfg.min_step_scale:
                return self._decide("shrink_step", Action(step_change=self.cfg.step_shrink))
            self.just_kicked = True
            return self._decide("kick", Action(perturbation="kick"))

        return self._decide("nothing", Action())

    def _decide(self, name: str, action: Action) -> Action:
        self.decisions[name] += 1
        return action
