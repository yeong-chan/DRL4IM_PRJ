"""DQN and Double DQN for CBMEnv.

The two differ only in which network picks the bootstrap action (see `_target`).
The network outputs (batch, M, A): M critics, A actions. Plain DQN is the M = 1 case;
the multi-critic agent in multicritic.py reuses everything here with M = 4.

Refinements, all off by default so the defaults are the plain algorithms:
  dueling      separate state-value and advantage streams
  center       reward centering: learn the value of (reward - average reward)
  lr_end_frac  linear learning-rate decay
  eval_every   keep the weights that score best on validation episodes
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from cbm.config import Scenario
from cbm.env import CBMEnv
from cbm.metrics import run_episode


@dataclass
class DQNConfig:
    double: bool = True
    hidden: int = 64            # paper: two hidden layers of 64 units
    gamma: float = 0.99         # paper
    # Everything below is our choice; the paper does not report it.
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    target_update: int = 500    # hard copy every N steps
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.3   # share of training spent annealing epsilon
    total_steps: int = 200_000
    seed: int = 0
    # Refinements.
    dueling: bool = False
    center: bool = False
    center_rate: float = 1e-3   # step size of the running average reward
    lr_end_frac: float = 1.0    # final learning rate as a fraction of lr
    eval_every: int = 0         # steps between validation runs; 0 = keep the final weights
    eval_start_frac: float = 0.5
    eval_episodes: int = 100
    # Q(s, a) = V(s) + sum over components of A_i(s, replace or keep) instead of one output per subset
    # (FactoredQNet; added 2026-12-10 for E30). False keeps the network of all earlier runs.
    factored: bool = False
    visit_term: bool = False    # with factored: add a term for "any replacement" (E31)


class QNet(nn.Module):
    """MLP -> (batch, M, A). With dueling, Q_m = V_m + A_m - mean(A_m) for every critic m."""

    def __init__(self, obs_dim, n_actions, hidden, n_critics=1, dueling=False):
        super().__init__()
        self.shape = (n_critics, n_actions)
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.adv = nn.Linear(hidden, n_critics * n_actions)
        self.val = nn.Linear(hidden, n_critics) if dueling else None

    def forward(self, x):
        h = self.trunk(x)
        q = self.adv(h).view(-1, *self.shape)
        if self.val is not None:
            q = self.val(h).unsqueeze(2) + q - q.mean(2, keepdim=True)
        return q


class ReplayBuffer:
    def __init__(self, size, obs_dim, rng, r_dim=1):
        self.s = np.zeros((size, obs_dim), np.float32)
        self.s2 = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros(size, np.int64)
        self.r = np.zeros((size, r_dim), np.float32)
        self.size, self.n, self.i, self.rng = size, 0, 0, rng

    def add(self, s, a, r, s2):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i] = s, a, r, s2
        self.i = (self.i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch):
        idx = self.rng.integers(0, self.n, batch)
        return (torch.from_numpy(x[idx]) for x in (self.s, self.a, self.r, self.s2))


class FactoredQNet(nn.Module):
    """Q_m(s, a) = V_m(s) + sum_i A_m,i(s, a_i), where a_i says whether component i is replaced.

    One advantage per component and option (2K outputs) instead of one per subset (2^K outputs).
    Each component's two advantages are centred, so V is the value of the average choice. The output
    has QNet's shape (batch, M, A) for the allowed actions, so targets, greedy choice and the
    replacement cap work as before. The sum cannot express every interaction between components
    (the set-up cost makes replacing two together cheaper than the sum of their parts); the trunk
    sees the whole state and can shift each component's advantage accordingly. (E30, 2026-12-10)
    """

    def __init__(self, obs_dim, actions, K, hidden, n_critics=1, visit_term=False):
        super().__init__()
        self.M, self.K = n_critics, K
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.val = nn.Linear(hidden, n_critics)
        self.adv = nn.Linear(hidden, n_critics * K * 2)
        # B[j, 2i + b] = 1 if action j replaces component i (b = 1) or keeps it (b = 0)
        bits = (np.asarray(actions)[:, None] >> np.arange(K)) & 1
        B = np.zeros((len(actions), 2 * K), np.float32)
        B[np.arange(len(actions))[:, None], 2 * np.arange(K) + bits] = 1.0
        self.register_buffer("B", torch.from_numpy(B))
        # Optional term for "this action is a visit" (replaces anything), added 2026-12-10 for E31.
        # The replacement cost of a visit is exactly set-up + a sum over the replaced components,
        # which the plain sum cannot express; with this term it can.
        self.visit = None
        if visit_term:   # registered only then, so the saved E30 networks still load
            self.visit = nn.Linear(hidden, n_critics)
            self.register_buffer("is_visit", torch.from_numpy((np.asarray(actions) != 0).astype(np.float32)))

    def forward(self, x):
        h = self.trunk(x)
        adv = self.adv(h).view(-1, self.M, self.K, 2)
        adv = (adv - adv.mean(3, keepdim=True)).reshape(-1, self.M, 2 * self.K)
        q = self.val(h).unsqueeze(2) + adv @ self.B.T
        if self.visit is not None:
            q = q + self.visit(h).unsqueeze(2) * self.is_visit
        return q


class DQNAgent:
    """Greedy policy over a trained Q-network; `act(obs) -> int` like every other policy."""

    r_dim = 1  # number of critics = size of the stored reward

    def __init__(self, scenario: Scenario, cfg: DQNConfig):
        self.sc, self.cfg = scenario, cfg
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.actions = np.array(scenario.actions)  # network output i means integer action actions[i]
        self.n_actions = len(self.actions)         # 2^K, fewer under a replacement cap
        self._setup_objectives()
        self.q = self._make_net()
        self.q_target = self._make_net()
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.r_bar = np.zeros(self.r_dim, np.float32)  # running average reward, used when cfg.center
        self.val_log = []

    def _setup_objectives(self):
        sc = self.sc
        # Cost per unit of (downtime, replacement cost, system failures, replacements).
        self.w = np.array([sc.c_D, 1.0, 0.0, 0.0])
        self.w_t = torch.ones(1)                 # how the critics are combined to choose actions
        self.reward_scale = sc.c_D * sc.cd_peak * sc.tau  # cost of one fully-down interval; keeps targets O(1)

    def _make_net(self):
        if self.cfg.factored:
            return FactoredQNet(self.sc.obs_dim, self.actions, self.sc.K, self.cfg.hidden, self.r_dim, self.cfg.visit_term)
        return QNet(self.sc.obs_dim, self.n_actions, self.cfg.hidden, self.r_dim, self.cfg.dueling)

    def _stored_reward(self, r, info):
        return r / self.reward_scale

    def _scalarize(self, q):
        """(batch, M, A) -> (batch, A): the value the policy is greedy for."""
        return (q * self.w_t.view(1, -1, 1)).sum(1)

    def _take(self, q, a):
        """Value of action a under every critic: (batch, M, A) -> (batch, M)."""
        return q.gather(2, a.view(-1, 1, 1).expand(-1, self.r_dim, 1)).squeeze(2)

    @torch.no_grad()
    def greedy_index(self, obs) -> int:
        """Index of the greedy action among the network outputs."""
        return int(self._scalarize(self.q(torch.as_tensor(obs).unsqueeze(0))).argmax(1))

    def act(self, obs):
        return int(self.actions[self.greedy_index(obs)])

    @torch.no_grad()
    def _target(self, r, s2):
        q_next = self.q_target(s2)
        # DDQN: the online net picks the next action. DQN: the target net picks it.
        chooser = self.q(s2) if self.cfg.double else q_next
        a_star = self._scalarize(chooser).argmax(1)
        if self.cfg.center:
            r = r - torch.from_numpy(self.r_bar)
        # The target net always scores the chosen action. No terminal states: the
        # horizon is a truncation, so we always bootstrap.
        return r + self.cfg.gamma * self._take(q_next, a_star)

    def _update(self, buf):
        s, a, r, s2 = buf.sample(self.cfg.batch_size)
        q_sa = self._take(self.q(s), a)
        loss = nn.functional.smooth_l1_loss(q_sa, self._target(r, s2))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return loss.item(), (q_sa.detach() * self.w_t).sum(1).mean().item() * self.reward_scale

    def objective(self, m: dict) -> float:
        """Weighted cost per unit time that this agent is trained to minimise."""
        return m["cost_rate"] + (self.w[2] * m["n_system_failures"] + self.w[3] * m["n_replacements"]) / self.sc.H

    def validate(self, first_seed: int = 5_000) -> float:
        """Mean objective of the greedy policy on validation episodes (not the test seeds)."""
        env = CBMEnv(self.sc)
        return float(np.mean([self.objective(run_episode(env, self, first_seed + i))
                              for i in range(self.cfg.eval_episodes)]))

    def train(self, log_every: int = 10_000, verbose: bool = True):
        """Returns a list of log rows (one per finished episode)."""
        cfg, sc = self.cfg, self.sc
        env = CBMEnv(sc)
        buf = ReplayBuffer(cfg.buffer_size, sc.obs_dim, self.rng, self.r_dim)
        n_updates = max(1, cfg.total_steps - cfg.learning_starts)
        sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda u: 1.0 - (1.0 - cfg.lr_end_frac) * min(1.0, u / n_updates))
        best_val, best_state = np.inf, None
        obs, _ = env.reset(seed=cfg.seed)
        log, ep_cost, ep, q_mean = [], np.zeros(4), 0, 0.0
        anneal = cfg.eps_fraction * cfg.total_steps
        for t in range(1, cfg.total_steps + 1):
            eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * t / anneal)
            a = int(self.rng.integers(self.n_actions)) if self.rng.random() < eps else self.greedy_index(obs)
            obs2, r, _, trunc, info = env.step(int(self.actions[a]))
            stored = self._stored_reward(r, info)
            if cfg.center:
                self.r_bar += cfg.center_rate * (stored - self.r_bar)
            buf.add(obs, a, stored, obs2)
            obs = obs2
            ep_cost += info["cost_vec"]

            if t >= cfg.learning_starts:
                _, q_mean = self._update(buf)
                sched.step()
            if t % cfg.target_update == 0:
                self.q_target.load_state_dict(self.q.state_dict())
            if cfg.eval_every and t % cfg.eval_every == 0 and t >= cfg.eval_start_frac * cfg.total_steps:
                val = self.validate()
                self.val_log.append({"step": t, "val_objective": val})
                if val < best_val:
                    best_val, best_state = val, copy.deepcopy(self.q.state_dict())

            if trunc:
                cost_rate = (sc.c_I * sc.n_steps + sc.c_D * ep_cost[0] + ep_cost[1]) / sc.H
                log.append({"step": t, "episode": ep, "eps": eps, "train_cost_rate": cost_rate, "q_mean": q_mean})
                ep, ep_cost = ep + 1, np.zeros(4)
                obs, _ = env.reset()
            if verbose and t % log_every == 0:
                recent = np.mean([row["train_cost_rate"] for row in log[-20:]])
                print(f"step {t:>7}  eps {eps:.2f}  train cost rate (last 20 ep) {recent:.2f}", flush=True)
        if best_state is not None:  # checkpoint selection: finish with the best validated weights
            self.q.load_state_dict(best_state)
        return log

    def save(self, path):
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        sd = torch.load(path)
        # Files saved by the first version of this code used other layer names.
        old = {"net.0.": "trunk.0.", "net.2.": "trunk.2.", "net.4.": "adv.", "heads.": "adv."}
        sd = {next((new + k[len(o):] for o, new in old.items() if k.startswith(o)), k): v for k, v in sd.items()}
        self.q.load_state_dict(sd)
        self.q_target.load_state_dict(self.q.state_dict())
