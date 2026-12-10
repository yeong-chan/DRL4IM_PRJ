"""One interface for every policy the simulator runs: act(obs) and explain(obs).

explain() says why the policy chose its action, in a form the UI can draw:
  "q"     learned agents (DQN, DDQN, Multi-Critic, tabular): expected cost of each action
  "dp"    exact optimum: expected cost-to-go of each action
  "rule"  threshold rules: level against the thresholds, and which condition fired
  "tree"  rules read off a policy (E15): the condition that matched per component
  "fixed" the paper's fixed rules
Costs are positive (lower is better). Every explain dict has "type" and "chosen" (integer action).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from cbm.config import Scenario
from cbm.env import OBJECTIVES, action_to_vec, vec_to_action
from policies.fixed import Constant, ReplaceFailed
from policies.threshold import Advance, Opportunistic, Phased, Rule, SingleThreshold
from scripts.extract_rules import features

TOP_ACTIONS = 8
GROUP_NAMES = ("off-peak", "peak", "last off-peak")


def blind_view(K: int) -> Callable[[np.ndarray], np.ndarray]:
    """Observation without the calendar one-hot: for agents trained with the calendar hidden."""
    return lambda obs: obs[:2 * K]


def _identity(obs):
    return obs


def _vec(a: int, K: int) -> list[int]:
    return [int(b) for b in action_to_vec(a, K)]


def _ranked(action_ids, costs, chosen: int, K: int, top: int = TOP_ACTIONS, extra=None) -> tuple[list[dict], list[int]]:
    """Actions sorted by cost (lowest first), at most `top`, always including the chosen one."""
    order = list(np.argsort(costs, kind="stable"))
    keep = order[:top]
    ci = int(np.flatnonzero(np.asarray(action_ids) == chosen)[0])
    if ci not in keep:
        keep[-1] = ci
    rows = [{"a": int(action_ids[i]), "vec": _vec(int(action_ids[i]), K), "cost": float(costs[i])} for i in keep]
    return rows, keep


class ConditionTree(Rule):
    """Policy of a tree from scripts/extract_rules.py, rebuilt from its "replace when" boxes.

    boxes[i] lists the regions where component i is replaced: {feature: [low, high]} with
    low < value <= high (None = unbounded). Failed components are always replaced; under a cap the
    places go to failed components first, then to the highest levels (as TreePolicy does)."""

    def __init__(self, sc: Scenario, boxes: list[list[dict]]):
        self.sc, self.boxes = sc, boxes
        self.bind(sc)

    @staticmethod
    def _inside(f: dict, box: dict) -> bool:
        return all((lo is None or f[k] > lo) and (hi is None or f[k] <= hi) for k, (lo, hi) in box.items())

    def matched(self, obs) -> list[dict | None]:
        out = []
        for i in range(self.sc.K):
            f = features(self.sc, obs, i)
            out.append(next((b for b in self.boxes[i] if self._inside(f, b)), None))
        return out

    def act(self, obs):
        failed, ratio = self.split(obs)
        rep = np.array([b is not None for b in self.matched(obs)])
        return vec_to_action(self.limit(rep | failed, failed, ratio, ratio))


class Method:
    """A policy plus what the UI needs to show it. Works with cbm.metrics.run_episode."""

    def __init__(self, key: str, label: str, kind: str, policy, sc: Scenario,
                 view: Callable | None = None, trained_on: str | None = None):
        self.key, self.label, self.kind, self.policy, self.sc = key, label, kind, policy, sc
        self.view = view or _identity
        self.trained_on = trained_on

    def bind(self, sc):
        if hasattr(self.policy, "bind"):
            self.policy.bind(sc)

    def reset(self):
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def act(self, obs) -> int:
        return int(self.policy.act(self.view(obs)))

    def explain(self, obs) -> dict:
        """Why the policy takes its action at this observation. Call before act (a DP policy counts its steps in act)."""
        o = self.view(obs)
        if self.kind in ("dqn", "multicritic"):
            return explain_q(self.policy, o)
        if self.kind == "tabular":
            return explain_tabular(self.policy, o)
        if self.kind == "dp":
            return explain_dp(self.policy, o)
        if self.kind == "tree":
            return explain_tree(self.policy, o)
        if self.kind == "rule":
            return explain_rule(self.policy, o, self.sc)
        return explain_fixed(self.policy, o, self.sc.K)

    def lane_meta(self) -> dict:
        p, K = self.policy, self.sc.K
        if isinstance(p, SingleThreshold):
            th = [float(v) for v in np.broadcast_to(p.theta, K)]
            return {"theta_L": th, "theta_U": th}
        if isinstance(p, Opportunistic):
            return {"theta_L": [float(v) for v in np.broadcast_to(p.theta_L, K)],
                    "theta_U": [float(v) for v in np.broadcast_to(p.theta_U, K)]}
        return {"theta_L": None, "theta_U": None}


@torch.no_grad()
def explain_q(agent, obs, top: int = TOP_ACTIONS) -> dict:
    q = agent.q(torch.as_tensor(np.asarray(obs, np.float32)).unsqueeze(0))          # (1, M, A)
    cost = -agent._scalarize(q)[0].numpy() * agent.reward_scale
    chosen = int(agent.actions[int(np.argmin(cost))])
    K = agent.sc.K
    rows, keep = _ranked(agent.actions, cost, chosen, K, top)
    out = {"type": "q", "chosen": chosen, "actions": rows,
           "units": "relative" if agent.cfg.center else "cost"}
    if agent.r_dim > 1:   # Multi-Critic: what each objective contributes to the weighted cost
        per = -(q[0] * agent.w_t.view(-1, 1)).numpy() * agent.reward_scale                 # (M, A)
        out["per_objective"] = {name: [float(per[m, i]) for i in keep] for m, name in enumerate(OBJECTIVES)}
    return out


def explain_tabular(agent, obs, top: int = TOP_ACTIONS) -> dict:
    s = agent.state(obs)
    cost = -agent.Q[s] * agent.reward_scale
    chosen = int(agent.Q[s].argmax())
    K = agent.K
    rows, _ = _ranked(np.arange(agent.n_actions), cost, chosen, K, top)
    ok, ratio = obs[:K] == 1, obs[K:2 * K]
    bins = np.where(ok, np.minimum((ratio * agent.cfg.n_bins).astype(int), agent.cfg.n_bins - 1), agent.cfg.n_bins)
    return {"type": "q", "chosen": chosen, "actions": rows, "units": "cost", "state_bins": [int(b) for b in bins]}


def explain_dp(policy, obs, top: int = TOP_ACTIONS) -> dict:
    cost = policy.q_values(obs)
    g = policy.g
    chosen = int(g.action_ids[int(np.argmin(cost))])
    rows, _ = _ranked(g.action_ids, cost, chosen, g.K, top)
    return {"type": "dp", "chosen": chosen, "actions": rows, "units": "cost"}


def _thresholds(rule, obs, failed, ratio):
    """(theta_L, theta_U, group name) in force for this observation."""
    K = len(ratio)
    if isinstance(rule, Advance):
        hi = np.asarray(rule.theta_U, float)
        m = rule.cap
        if m is not None and m < K:
            r = np.where(failed, 1.0, ratio)
            busy = np.array([np.sort(np.delete(r, i))[-m] for i in range(K)])
            hi = hi - rule.advance * (busy >= rule.level)
        return np.minimum(rule.theta_L, hi), hi, None
    if isinstance(rule, Phased):
        g = int(rule.group_of[int(np.argmax(obs[2 * K:]))])
        return rule.theta_L[g], rule.theta_U[g], GROUP_NAMES[g]
    if isinstance(rule, Opportunistic):
        return np.broadcast_to(rule.theta_L, K), np.broadcast_to(rule.theta_U, K), None
    th = np.broadcast_to(rule.theta, K)
    return th, th, None


def explain_rule(rule, obs, sc: Scenario) -> dict:
    failed, ratio = rule.split(obs)
    lo, hi, group = _thresholds(rule, obs, failed, ratio)
    chosen = int(rule.act(obs))
    vec = action_to_vec(chosen, len(ratio))
    visit = bool((failed | (ratio >= hi)).any())
    reasons = []
    for i in range(len(ratio)):
        r = "failed" if failed[i] else "trigger" if ratio[i] >= hi[i] else "opportunistic" if visit and ratio[i] >= lo[i] else None
        if r is not None and not vec[i]:
            r = "capped"
        reasons.append(r)
    return {"type": "rule", "chosen": chosen, "levels": [float(v) for v in ratio], "failed": [bool(f) for f in failed],
            "theta_L": [float(v) for v in lo], "theta_U": [float(v) for v in hi], "visit": visit,
            "reasons": reasons, "group": group}


def explain_tree(tree: ConditionTree, obs) -> dict:
    chosen = int(tree.act(obs))
    vec = action_to_vec(chosen, tree.sc.K)
    boxes = tree.matched(obs)
    comps = [{"replace": bool(vec[i]), "box": boxes[i],
              "features": {k: float(v) for k, v in features(tree.sc, obs, i).items()}} for i in range(tree.sc.K)]
    return {"type": "tree", "chosen": chosen, "components": comps}


def explain_fixed(policy, obs, K: int) -> dict:
    chosen = int(policy.act(obs))
    if isinstance(policy, ReplaceFailed):
        return {"type": "fixed", "chosen": chosen, "rule": "replace_failed"}
    assert isinstance(policy, Constant)
    return {"type": "fixed", "chosen": chosen, "replace": _vec(chosen, K)}
