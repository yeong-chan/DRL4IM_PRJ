"""Gymnasium environment for periodic-inspection CBM of a K-component series system."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .config import Scenario
from .degradation import first_passage

# Order of the per-step objective vector in info["cost_vec"] (all "lower is better").
OBJECTIVES = ("downtime", "replacement_cost", "system_failure", "n_replacements")


def action_to_vec(action: int, K: int) -> np.ndarray:
    """Integer action -> binary replacement vector (bit k = replace component k)."""
    return (int(action) >> np.arange(K)) & 1


def vec_to_action(vec) -> int:
    return int(sum(int(b) << k for k, b in enumerate(vec)))


class CBMEnv(gym.Env):
    """One step = decide replacements at an inspection, then degrade for tau.

    obs    = [o_1..o_K, d_1/delta_1..d_K/delta_K], o_i = 1 if component i has not failed
             (+ a one-hot position in the cycle when the scenario has a production calendar)
    action = integer in [0, 2^K), see action_to_vec; scenario.actions lists those a cap allows
    reward = -(c_D * downtime + replacement cost)   (paper Eq. 6; inspection cost excluded)
    info["cost_vec"] = per-objective costs for this step, ordered as OBJECTIVES

    A failed system stays down until the failed component is replaced. By default
    nothing forces that replacement (as in the paper); scenario.forced_repair=True
    adds failed components to every action.
    Reaching the horizon truncates the episode; it never terminates.
    """

    metadata = {"render_modes": []}

    def __init__(self, scenario: Scenario):
        self.sc = scenario
        self.K = scenario.K
        self.delta = np.array(scenario.delta, dtype=float)
        self.c_R = np.array(scenario.c_R, dtype=float)
        self.action_space = gym.spaces.Discrete(2 ** self.K)
        self.observation_space = gym.spaces.Box(0.0, np.inf, (scenario.obs_dim,), np.float32)
        self.d = np.zeros(self.K)
        self.j = 0
        self._noise_rng = np.random.default_rng()
        self._readings = []

    def _read(self):
        """What the inspection shows of the degradation: d / delta, plus noise when the scenario has any."""
        ratio = self.d / self.delta
        if self.sc.noise_sd > 0:
            ratio = np.maximum(ratio + self._noise_rng.normal(0.0, self.sc.noise_sd, self.K), 0.0)
            ratio = np.where(self.d >= self.delta, np.maximum(ratio, 1.0), ratio)   # a failed component is seen as failed
        return ratio.astype(np.float32)

    def _obs(self):
        """[flags, newest reading, (calendar one-hot), older readings...]; the layout of the usual observation
        (history = 1) is unchanged, and rules read only the first 2K entries and the calendar."""
        self._readings.insert(0, self._read())
        del self._readings[self.sc.history:]
        o = (self.d < self.delta).astype(np.float32)
        obs = [o, self._readings[0]]
        L = len(self.sc.c_D_profile)
        if L and self.sc.show_calendar:  # where the coming interval lies in the production calendar
            pos = np.zeros(L, np.float32)
            pos[self.j % L] = 1.0
            obs.append(pos)
        for i in range(1, self.sc.history):  # older readings, newest first; before the start: the true state 0
            obs.append(self._readings[i] if i < len(self._readings) else np.zeros(self.K, np.float32))
        return np.concatenate(obs)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.d = np.zeros(self.K)
        self.j = 0
        self._readings = []
        # own stream for the noise, so that the degradation paths of a seed do not depend on the noise level;
        # without a seed the stream continues, so a training run (only its first reset is seeded) is reproducible
        if seed is not None:
            self._noise_rng = np.random.default_rng(seed + 7919)
        return self._obs(), {}

    def step(self, action):
        sc = self.sc
        a = action_to_vec(action, self.K)
        if sc.forced_repair:
            a = a | (self.d >= self.delta)
        if sc.max_replacements is not None and a.sum() > sc.max_replacements:
            raise ValueError(f"action {action} replaces {int(a.sum())} components; the cap is {sc.max_replacements}")
        self.d = np.where(a == 1, 0.0, self.d)  # perfect, instantaneous replacement
        for r in self._readings:                  # readings of a replaced component describe the old one: after the
            r[a == 1] = 0.0                       # replacement its state is known to be 0 (the same reset the filtered rule makes)
        n_rep = int(a.sum())
        repl_cost = float(a @ self.c_R) - sc.joint_discount * max(n_rep - 1, 0)

        n_comp_failed = 0
        if (self.d >= self.delta).any():  # failed component left in place: still down
            downtime, failure = sc.tau, 0
        else:
            stop = sc.repl_time if n_rep > 0 else 0.0   # machine stopped for the replacement; nothing degrades
            run = sc.tau - stop
            times, incs = sc.process.sample_path(self.np_random, run)
            self.d, t_fail = first_passage(self.d, times, incs, self.delta)
            failure = int(t_fail is not None)
            downtime = stop + (run - t_fail if failure else 0.0)
            n_comp_failed = int((self.d >= self.delta).sum())

        # With a calendar, downtime is counted in cost-equivalent time (hours x multiplier of this
        # interval), so c_D times it is always the downtime cost. Without one the two are the same.
        cost_dt = downtime * sc.cd_multiplier(self.j)
        self.j += 1
        reward = -(sc.c_D * cost_dt + repl_cost)
        info = {
            "cost_vec": np.array([cost_dt, repl_cost, failure, n_rep], dtype=float),
            "n_comp_failed": n_comp_failed,
            "downtime_raw": downtime,
        }
        return self._obs(), reward, False, self.j >= sc.n_steps, info
