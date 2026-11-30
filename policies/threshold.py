"""Threshold heuristics on the normalised degradation d_i / delta_i.

Both always replace failed components (otherwise the system would stay down).
"""
from __future__ import annotations

import numpy as np

from cbm.env import vec_to_action


class Rule:
    """Shared parts: reading the observation, and keeping within a replacement cap.

    `evaluate` calls bind(scenario) before an episode. Unbound rules assume the plain
    observation [flags, ratios] and no cap.
    """

    K = None
    cap = None
    by_level = False   # who goes first under a cap: False = largest margin over the threshold, True = highest level

    def bind(self, sc):
        self.K, self.cap = sc.K, sc.max_replacements

    def split(self, obs):
        K = self.K or len(obs) // 2
        return obs[:K] == 0, obs[K:2 * K]  # failed flags, degradation ratios

    def limit(self, replace, failed, margin, ratio):
        """At most `cap` replacements: failed components first, then by margin over the threshold or by level."""
        if self.cap is None or replace.sum() <= self.cap:
            return replace
        score = np.where(failed, np.inf, ratio if self.by_level else margin)
        keep = np.argsort(-np.where(replace, score, -np.inf), kind="stable")[:self.cap]
        out = np.zeros_like(replace)
        out[keep] = True
        return out


class SingleThreshold(Rule):
    """Replace component i when d_i / delta_i >= theta_i (scalar theta = shared level)."""

    def __init__(self, theta, by_level=False):
        self.theta = np.asarray(theta, dtype=float)
        self.by_level = by_level

    def act(self, obs):
        failed, ratio = self.split(obs)
        return vec_to_action(self.limit(failed | (ratio >= self.theta), failed, ratio - self.theta, ratio))


class Opportunistic(Rule):
    """Two-level rule: a visit is triggered when any component is failed or above
    theta_U; during a visit every component above theta_L is replaced as well."""

    def __init__(self, theta_L, theta_U, by_level=False):
        self.theta_L = np.asarray(theta_L, dtype=float)
        self.theta_U = np.asarray(theta_U, dtype=float)
        self.by_level = by_level

    def act(self, obs):
        failed, ratio = self.split(obs)
        if not (failed | (ratio >= self.theta_U)).any():
            return 0
        return vec_to_action(self.limit(failed | (ratio >= self.theta_L), failed, ratio - self.theta_L, ratio))


class Phased(Rule):
    """Two-level rule with its own thresholds for every group of positions in the production calendar.

    group_of[p] is the group of cycle position p. theta_L[g] and theta_U[g] are the K thresholds used
    when the coming interval belongs to group g.
    """

    def __init__(self, theta_L, theta_U, group_of):
        self.theta_L = np.asarray(theta_L, dtype=float)   # (groups, K)
        self.theta_U = np.asarray(theta_U, dtype=float)
        self.group_of = np.asarray(group_of, dtype=int)

    def act(self, obs):
        failed, ratio = self.split(obs)
        g = self.group_of[int(np.argmax(obs[2 * len(ratio):]))]
        lo, hi = self.theta_L[g], self.theta_U[g]
        if not (failed | (ratio >= hi)).any():
            return 0
        return vec_to_action(self.limit(failed | (ratio >= lo), failed, ratio - lo, ratio))


class Advance(Rule):
    """Two-level rule for a machine with a replacement cap m, with one addition read off the optimal policy
    (experiment E15): a component triggers a visit already at theta_U - advance when at least m other
    components are at or above `level`, so that not everything falls due at the same visit.
    Without a cap nothing is advanced and this is the two-level rule."""

    def __init__(self, theta_L, theta_U, advance, level, by_level=False):
        self.by_level = by_level
        self.theta_L = np.asarray(theta_L, dtype=float)
        self.theta_U = np.asarray(theta_U, dtype=float)
        self.advance = np.asarray(advance, dtype=float)
        self.level = np.asarray(level, dtype=float)

    def act(self, obs):
        failed, ratio = self.split(obs)
        K, m = len(ratio), self.cap
        hi = self.theta_U
        if m is not None and m < K:
            r = np.where(failed, 1.0, ratio)
            busy = np.array([np.sort(np.delete(r, i))[-m] for i in range(K)])   # m-th most worn of the others
            hi = hi - self.advance * (busy >= self.level)
        lo = np.minimum(self.theta_L, hi)
        if not (failed | (ratio >= hi)).any():
            return 0
        return vec_to_action(self.limit(failed | (ratio >= lo), failed, ratio - lo, ratio))
