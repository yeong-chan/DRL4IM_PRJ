"""Multi-critic (D)DQN: one Q-head per objective, actions chosen by the weighted sum.

Critic m learns Q_m(s, a) = expected discounted sum of objective m alone
(downtime, replacement cost, system failures, replacements) under the policy
that is greedy for sum_m w_m Q_m. With w = (c_D, 1, 0, 0) the weighted sum is the
paper's cost, so the agent must behave like plain DDQN.

Everything except the reward vector and the weights is inherited from DQNAgent.
"""
from __future__ import annotations

import numpy as np
import torch

from cbm.config import Scenario
from cbm.env import OBJECTIVES
from .dqn import DQNAgent, DQNConfig


class MultiCriticAgent(DQNAgent):
    r_dim = len(OBJECTIVES)

    def __init__(self, scenario: Scenario, cfg: DQNConfig, w=None):
        self._w_arg = w
        super().__init__(scenario, cfg)

    def _setup_objectives(self):
        sc = self.sc
        # Weights are in natural units: cost per unit of each objective.
        self.w = np.array(self._w_arg if self._w_arg is not None else (sc.c_D, 1.0, 0.0, 0.0), dtype=float)
        # Per-step maximum of each objective, so every critic sees rewards in [-1, 0].
        self.scales = np.array([sc.tau * sc.cd_peak, sum(sc.c_R), 1.0, sc.K], dtype=float)
        self.w_t = torch.tensor(self.w * self.scales, dtype=torch.float32)
        self.reward_scale = 1.0  # the weighted sum of critics is already in cost units

    def _stored_reward(self, r, info):
        return (-info["cost_vec"] / self.scales).astype(np.float32)

    @torch.no_grad()
    def critic_values(self, obs) -> dict:
        """Per-objective Q-values in natural units (negative expected discounted totals;
        relative to the average rate when reward centering is on)."""
        q = self.q(torch.as_tensor(obs).unsqueeze(0))[0].numpy() * self.scales[:, None]
        return dict(zip(OBJECTIVES, q))
