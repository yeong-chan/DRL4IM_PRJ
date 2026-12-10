"""A threshold rule on a smoothed reading (E22): the fair baseline when the inspection is noisy.

The raw rule sees one noisy reading per component. This wrapper gives the same rule the information that a deep agent
with several readings could use: it keeps an estimate of every component's degradation ratio and corrects it with
each new reading (a fixed-gain filter).

    prediction  = estimate after the last visit + mean degradation per interval (known from the model, as the DP knows it)
    estimate    = prediction + gain * (reading - prediction)        gain = 1: the raw reading

A component that was replaced restarts at 0; a failed component is seen exactly (the flags are exact).
The estimate is reset at the start of every episode. `gain` is tuned together with the thresholds.
"""
from __future__ import annotations

import numpy as np

from cbm.env import action_to_vec

_DRIFT = {}


def mean_increment(sc) -> np.ndarray:
    """Mean degradation per inspection interval in units of the threshold, from 4000 simulated intervals."""
    if sc.name not in _DRIFT:
        rng = np.random.default_rng(0)
        tot = np.zeros(sc.K)
        for _ in range(4000):
            _, incs = sc.process.sample_path(rng, sc.tau)
            tot += incs.sum(axis=0) if len(incs) else 0.0
        _DRIFT[sc.name] = tot / 4000 / np.array(sc.delta, float)
    return _DRIFT[sc.name]


class Filtered:
    def __init__(self, base, gain: float):
        self.base, self.gain = base, float(gain)
        self.post = None
        self.K = None

    def bind(self, sc):
        self.base.bind(sc)
        self.K, self.m = sc.K, mean_increment(sc)

    def reset(self):
        self.post = None

    def act(self, obs):
        K = self.K
        flags, reading = np.asarray(obs[:K]), np.asarray(obs[K:2 * K], float)
        if self.post is None:
            est = reading.copy()
        else:
            pred = self.post + self.m
            est = pred + self.gain * (reading - pred)
        est = np.where(flags == 0, 1.0, np.maximum(est, 0.0))
        seen = np.array(obs, float)
        seen[K:2 * K] = est
        a = self.base.act(seen)
        self.post = np.where(action_to_vec(a, K) == 1, 0.0, est)
        return a
